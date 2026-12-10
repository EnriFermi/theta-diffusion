"""Gaussian diffusion over Theta latent vectors; at every step the denoiser sees the task loss gradient on a batch.

What the current method uses. Optimization through the denoiser (src/through_denoiser.py) needs only `schedule`,
`clean_estimate`, the `Denoiser` called with the gradient input switched off (use_grad = 0), `adam_direction`,
`no_moments` and `running_mean`. The two procedures `sample` (the reverse process from noise) and `optimize` (the
denoiser as an optimizer from its own states) are the "Plan A" procedures: they produce the reverse-process figure,
the hybrid (a short diffusion run continued by Adam) and the training of the 30M-parameter model.
The other options below are research variants; they are kept because some trained checkpoints depend on them.

The diffusion variable is the normalized offset of a network's latent vectors from its anchors:
x_0 = (u - a - m) / d, where u are the final latent vectors of a trained network, a = shell(encode(w0)) are the anchors
(the latent vectors of its initialization w0), and m, d are the mean and the spread of the offset for every coordinate.
A point x is the latent point z = a + m + d x, and the network weights are w0 + decode(shell(z)) - decode(a).
Forward process: x_t = alpha(t) x_0 + sigma(t) eps. The schedule is either the cosine one with alpha^2 + sigma^2 = 1, or
a table {"t", "alpha", "sigma"}, for example one aligned with the course of the Adam loss (argument table; None means
cosine). For any schedule the denoiser predicts v = (alpha eps - sigma x_0) / s with s^2 = alpha^2 + sigma^2 (a target
of unit scale at every noise level), so that x̂_0 = (alpha x_t - sigma s v) / s^2 (clean_estimate): at low noise this is
almost x_t itself plus a small correction, at alpha = 0 it is minus the output; with alpha^2 + sigma^2 = 1 it is the
usual v-prediction.

The reverse process is an optimizer: one step = one gradient on a batch of images. The gradient is computed either at
the noisy point x_t itself, or at the clean estimate x̂_0 that the denoiser gives without the gradient (blind_estimate):
at noticeable noise the network at x_t does not work, and the gradient there says little about the task.

The denoiser as an optimizer from its own states (optimize): the state y is the network itself, without noise. At every
step the gradient and the batch loss are computed at y, the noise level t is read from the loss (level_from_loss: the
level at which noisy solutions have this loss), the denoiser gets alpha(t) y as a noisy point of that level, and the
new state is the estimate x̂_0. The noise level sets the size of the correction. Training on such states is train.py
--own-states.

Research variants (all off by default):
  memory (Denoiser(memory=True)): a fifth input per chunk, the memory of past gradients, i.e. the direction of an Adam
    step over the gradients of the chain (adam_direction); it is zero for noised training examples;
  drift ("Adam and correction", train.py --adam-step): before the denoiser pass the state is moved by one Adam step of
    the authors' method, and the denoiser corrects the moved point; still one gradient per step;
  floor (train.py --step-floor): the step of the state is stretched to the size of the Adam step when the model
    proposes a shorter one: the model picks the direction and may step further, but cannot stand still;
  average: the network reported after a step is a weighted mean of the states of the chain (running_mean);
  own_adam, innovation, guidance, blind: other ways of turning the denoiser outputs into a step (see optimize);
  evidence clock (level_from_steps, train.py --evidence): the noise level follows the number of steps taken instead of
    the batch loss.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def schedule(t, table=None):
    """alpha(t), sigma(t); t in [0, 1], t = 0 is clean data. table = None is the variance-preserving cosine schedule;
    otherwise a dictionary {"t", "alpha", "sigma"} of nodes (t increasing from 0 to 1) with linear interpolation."""
    if table is None:
        return torch.cos(0.5 * math.pi * t), torch.sin(0.5 * math.pi * t)
    t = torch.as_tensor(t, dtype=torch.float32, device=table["t"].device)
    right = torch.searchsorted(table["t"], t, right=True).clamp(1, len(table["t"]) - 1)
    t0, t1 = table["t"][right - 1], table["t"][right]
    w = ((t - t0) / (t1 - t0)).clamp(0, 1)
    return tuple(table[key][right - 1] + w * (table[key][right] - table[key][right - 1]) for key in ("alpha", "sigma"))


def clean_estimate(out, x, t, table=None):
    """Clean estimate x̂_0 = (alpha x - sigma s v) / s^2 from the denoiser output v, s^2 = alpha^2 + sigma^2.
    The only place that defines what the denoiser predicts; the training target for v is set in train.noised."""
    alpha, sigma = schedule(t, table)
    if alpha.dim() > 0:
        alpha, sigma = alpha[:, None, None], sigma[:, None, None]
    total = alpha ** 2 + sigma ** 2
    return (alpha * x - sigma * total.sqrt() * out) / total


def fourier(x, size, top=1000.0):
    """Sines and cosines of a scalar x on a geometric grid of frequencies from 1 to `top`."""
    freqs = torch.exp(torch.linspace(0, math.log(top), size // 2, device=x.device))
    angles = x[..., None].float() * freqs
    return torch.cat([angles.sin(), angles.cos()], dim=-1)


def normalize_gradient(grad):
    """The gradient with respect to z divided by its root mean square over the network, and the base-10 logarithm of
    that value."""
    scale = grad.float().pow(2).mean(dim=(1, 2), keepdim=True).sqrt()
    return grad / (scale + 1e-20), torch.log10(scale.flatten() + 1e-20)


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.condition = nn.Linear(width, width)
        self.norm_attention = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.project = nn.Linear(width, width)
        self.norm_mlp = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, x, condition):
        x = x + self.condition(condition)[:, None]
        nets, tokens, width = x.shape
        q, k, v = self.qkv(self.norm_attention(x)).view(nets, tokens, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        attention = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(nets, tokens, width)
        x = x + self.project(attention)
        return x + self.mlp(self.norm_mlp(x))


class Denoiser(nn.Module):
    """A transformer over the chunks of a network. Input per chunk: x_t, the normalized task gradient, the point where
    the gradient was computed, the anchors a, the features of the chunk position (and, with memory=True, the memory of
    past gradients). Condition of the whole network: t, the gradient scale, the batch loss at the point where the
    gradient was computed, and the flag "gradient on"."""

    def __init__(self, width=768, depth=12, heads=12, latent=128, place=512 + 2 * 64, memory=False):
        super().__init__()
        self.memory = memory  # fifth input per chunk: the memory of past gradients (adam_direction)
        self.inputs = nn.Linear((5 if memory else 4) * latent, width)
        self.place = nn.Linear(place, width)
        self.condition = nn.Sequential(nn.Linear(3 * 128 + 1, width), nn.SiLU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList([Block(width, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(width)
        self.output = nn.Linear(width, latent)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, x, t, grad, loss, anchor, place, use_grad, point=None, momentum=None):
        """x [networks, chunks, 128]; t [networks]; grad like x (raw gradient with respect to x); loss [networks], the
        loss of the batch the gradient was computed on; anchor, the anchors a, like x; place [1, chunks, features];
        use_grad [networks] of 0 and 1 (0 switches off the gradient, the loss and the point); point like x, the point
        where the gradient was computed (None: x itself); momentum like x, the memory of past gradients (None: zeros;
        used only with memory=True)."""
        grad, log_scale = normalize_gradient(grad)
        on = use_grad.to(x.dtype)
        grad = grad * on[:, None, None]
        point = (x if point is None else point) * on[:, None, None]
        inputs = x
        parts = [inputs, grad, anchor, point]
        if self.memory:
            parts.append(torch.zeros_like(inputs) if momentum is None else momentum)
        x = self.inputs(torch.cat(parts, dim=-1)) + self.place(place)
        log_loss = torch.log10(loss.float().clamp(min=1e-6)) * on
        condition = torch.cat([fourier(t, 128), fourier(log_scale * on, 128, top=30.0), fourier(log_loss, 128, top=30.0),
                               on[:, None]], dim=-1)
        condition = self.condition(condition.to(inputs.dtype))
        for block in self.blocks:
            x = block(x, condition)
        return self.output(self.norm(x))


def place_features(theta):
    """Features of a chunk's position: Theta's text embedding of the tensor, and sinusoids of the row number and of the
    chunk number within the row."""
    positions = theta["positions"][..., 1:].float()  # columns "row" and "chunk within the row"
    # Frequencies from 1 down to 0.01 radian per unit of the number: neighbouring and distant chunks are told apart.
    return torch.cat([theta["lape"].float(), fourier(positions[..., 0], 64, top=0.01), fourier(positions[..., 1], 64, top=0.01)], dim=-1)


def blind_estimate(denoiser, x, t, table=None):
    """Clean estimate x̂_0 from the prediction without the task gradient. denoiser(x, t, grad, loss, use_grad, point)
    as in sample."""
    out = denoiser(x, t, torch.zeros_like(x), torch.ones_like(t), torch.zeros_like(t), torch.zeros_like(x))
    return clean_estimate(out, x, t, table)


def level_from_loss(loss, clock):
    """Noise level t at which noisy solutions have the batch loss `loss`: linear interpolation in the table
    clock = {"loss", "t"} (loss increasing); outside the table, the end levels."""
    loss = loss.float().contiguous()
    right = torch.searchsorted(clock["loss"], loss).clamp(1, len(clock["loss"]) - 1)
    low, high = clock["loss"][right - 1], clock["loss"][right]
    w = ((loss - low) / (high - low).clamp(min=1e-6)).clamp(0, 1)
    return clock["t"][right - 1] + w * (clock["t"][right] - clock["t"][right - 1])


def level_from_steps(count, clock):
    """Noise level t of the state after `count` steps, by the law of accumulating evidence: the variance sigma^2
    decreases like the posterior variance after `count` independent observations, sigma_k^2 = sigma_0^2 k0 / (k0 + k).
    clock = {"k0", "sigma"}: k0 is how many times the noise of one observation exceeds the initial spread, sigma is
    sigma_0 (the level at the initialization). The pull on the state per step, about sigma_k^2, decreases like 1 / k:
    the memory of the state grows with the number of steps, and there is no fixed point. Cosine schedule only
    (sigma = sin(pi t / 2))."""
    sigma = clock["sigma"] * (clock["k0"] / (clock["k0"] + count)).sqrt()
    return torch.asin(sigma) * 2 / math.pi


def state_input(y, loss, clock, table=None, count=None):
    """Denoiser input for a noise-free state network y, and its noise level t: the point alpha(t) y. The level comes
    from the batch loss at y (clock {"loss", "t"}, level_from_loss) or from the number of steps already taken, count
    (law {"k0", "sigma"}, level_from_steps)."""
    t = level_from_steps(count.float(), clock) if "k0" in clock else level_from_loss(loss, clock)
    return schedule(t, table)[0][:, None, None] * y, t


def no_moments(y):
    """Empty memory of the chains for adam_direction: gradient moments and the number of steps taken."""
    return {"m": torch.zeros_like(y), "v": torch.zeros_like(y), "count": torch.zeros(y.shape[0], device=y.device)}


def adam_direction(grad, moments, beta=0.9):
    """The optimizer's memory of past gradients: the Adam step direction m̂ / sqrt(v̂) over the gradients of the chain,
    the current one included (moments beta and 0.999 with bias correction). moments (no_moments) is updated in place."""
    moments["count"] += 1
    moments["m"].lerp_(grad, 1 - beta)
    moments["v"].lerp_(grad * grad, 0.001)
    count = moments["count"][:, None, None]
    return (moments["m"] / (1 - beta ** count)) / ((moments["v"] / (1 - 0.999 ** count)).sqrt() + 1e-12)


ADAM_STEP = 0.03  # learning rate of Adam on the latent vectors in the authors' method (benchmark.LR["sphere"])


def not_shorter(move, least):
    """The step `move` stretched to the root-mean-square size of the step `least` if it is shorter (each network has
    its own size)."""
    size = lambda step: step.pow(2).mean((1, 2), keepdim=True).sqrt()
    return move * (size(least) / size(move).clamp_min(1e-12)).clamp_min(1.0)


def running_mean(total, y, count, average):
    """Weighted mean of the chain states y_1..y_n with weights proportional to average^(n - i): recent states weigh
    more, the starting point is not included. total is the accumulated sum of past states (zero for a new chain), y the
    new state, count the number of states including the new one. Returns the new sum and the mean."""
    total = total.lerp(y, 1 - average)
    return total, total / (1 - average ** count)[:, None, None]


@torch.no_grad()
def optimize(denoiser, gradient_at, y, steps, clock, table=None, on_step=None, drift=None, average=None, floor=None,
             innovation=False, own_adam=None, blind=False, guidance=1.0):
    """The denoiser as an optimizer from the state y (the network itself, without noise); one step = one gradient.
    Step: the gradient and the batch loss at y, the input (state_input), the new state is the estimate x̂_0 with the
    gradient.
    drift (None or ADAM_STEP / d, d the scale of the diffusion variable): variant "Adam and correction": the input is
    not y but y moved by one Adam step of the authors' method, y - drift * Adam direction; the gradient point stays y.
    floor (None or ADAM_STEP / d): the step of the state is not shorter than the Adam step floor * Adam direction
    (not_shorter).
    average (None or a coefficient): the result of a step is the weighted mean of the states (running_mean), not the
    state itself.
    innovation: the new state is not the estimate itself, but the input point plus what the gradient added to the
    estimate: the estimate with the gradient minus the estimate without it (blind_estimate). The pull towards a likely
    point, common to both estimates, cancels.
    own_adam (None or a dictionary): Adam on top of the model predictions. The offset from the estimate, y - x̂_0, goes
    into Adam instead of the gradient (own moments 0.9 and 0.999); the new state is y - step * direction, with step in
    units of the diffusion variable: Adam sets the step length, the model only the direction. longer: the model makes
    the step itself while its step is longer than the Adam step (each network compared separately); the moments keep
    accumulating all the time. gradient_part: Adam gets not the whole offset but what the gradient added to the
    estimate, the estimate without the gradient minus the estimate with it (blind_estimate). pinned: the step length is
    exactly the length of the Adam step over the gradients (step * size of the Adam direction), the direction is a
    moving average of the predictions with coefficient 0.9, without per-coordinate normalization, so inconsistent
    predictions cannot shorten the step.
    guidance w: estimate = estimate without the gradient + w * (estimate with the gradient - estimate without it); w > 1
    amplifies what the task gradient added to the estimate (classifier-free guidance, Ho and Salimans,
    https://arxiv.org/abs/2207.12598).
    blind: the model does not see the task gradient: the estimate x̂_0 is taken without the gradient, the loss, the
    state and the memory (blind_estimate); the gradient is left only in the Adam step with drift. Reference row
    "knowledge of the dataset without the gradient".
    denoiser and gradient_at as in sample; denoiser also takes the input momentum (a model without memory ignores it);
    on_step(step number, result of the step) is called after every step; the last state is returned."""
    ones, moments, total = torch.ones(y.shape[0], device=y.device), no_moments(y), torch.zeros_like(y)
    own_moments, size = no_moments(y), lambda move: move.pow(2).mean((1, 2), keepdim=True).sqrt()
    for step in range(1, steps + 1):
        grad, loss = gradient_at(y)
        direction = adam_direction(grad, moments)
        x, t = state_input(y if drift is None else y - drift * direction, loss, clock, table, moments["count"] - 1)
        estimate = (blind_estimate(denoiser, x, t, table) if blind
                    else clean_estimate(denoiser(x, t, grad, loss, ones, y, direction), x, t, table))
        if guidance != 1.0:
            without = blind_estimate(denoiser, x, t, table)
            estimate = without + guidance * (estimate - without)
        if innovation:
            estimate = x / schedule(t, table)[0][:, None, None] + estimate - blind_estimate(denoiser, x, t, table)
        if own_adam is not None:
            signal = blind_estimate(denoiser, x, t, table) - estimate if own_adam.get("gradient_part") else y - estimate
            if own_adam.get("pinned"):
                own_moments["m"].lerp_(signal, 0.1)
                push = own_adam["step"] * size(direction) * own_moments["m"] / size(own_moments["m"]).clamp_min(1e-12)
            else:
                push = own_adam["step"] * adam_direction(signal, own_moments)
            estimate = torch.where(size(estimate - y) >= size(push), estimate, y - push) if own_adam.get("longer") else y - push
        y = result = estimate if floor is None else y + not_shorter(estimate - y, floor * direction)
        if average is not None:
            total, result = running_mean(total, y, moments["count"], average)
        if on_step is not None:
            on_step(step, result)
    return y


@torch.no_grad()
def sample(denoiser, gradient_at, x, times, guidance=1.0, on_step=None, gradient_point="noisy", table=None):
    """The reverse process (deterministic DDIM step) from x = x_{times[0]} to times[-1]; one gradient per step.
    Step: the estimate x̂_0, the noise estimate e = (x - alpha x̂_0) / sigma, x' = alpha' x̂_0 + sigma' e; at t' = 0
    this is x̂_0. Start from pure noise: x = sigma(1) eps (sigma(1) = 1 for the cosine schedule). table: the schedule
    (schedule).

    denoiser(x, t, grad, loss, use_grad, point, momentum=None) is the denoiser output (the anchors and the chunk
    positions are already bound; momentum is needed only by optimize);
    clean_estimate turns it into x̂_0.
    gradient_at(point) returns the gradient of the task loss with respect to point on a fresh batch of images, and the
    batch loss [networks].
    gradient_point: where the gradient is computed (the same point goes to the input point):
      noisy: at x_t itself;
      estimate: at the clean estimate x̂_0 without the gradient (one more denoiser pass per step, still one gradient).
    guidance = 1 uses the prediction with the gradient as is; 0 the prediction without the gradient; above 1 amplifies
    the difference from the prediction without the gradient (the denoiser is called once more, still one task
    gradient).
    on_step(step number, estimate of x_0) is called after every step.
    """
    ones = torch.ones(x.shape[0], device=x.device)
    for step, (now, then) in enumerate(zip(times[:-1], times[1:]), start=1):
        t = ones * now
        if guidance == 0:  # only the prediction without the gradient: the task gradient is not needed and not computed
            v = denoiser(x, t, torch.zeros_like(x), ones, 0 * ones, torch.zeros_like(x))
        else:
            point = blind_estimate(denoiser, x, t, table) if gradient_point == "estimate" else x
            grad, loss = gradient_at(point)
            v = denoiser(x, t, grad, loss, ones, point)
            if guidance != 1.0:
                blind = denoiser(x, t, grad, loss, 0 * ones, point)
                v = blind + guidance * (v - blind)
        clean = clean_estimate(v, x, t, table)
        alpha, sigma = schedule(now, table)
        noise = (x - alpha * clean) / sigma
        alpha, sigma = schedule(then, table)
        x = clean if then == 0 else alpha * clean + sigma * noise
        if on_step is not None:
            on_step(step, clean)
    return x

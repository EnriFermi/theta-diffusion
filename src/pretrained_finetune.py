"""Control "a pretrained start" (figure "Take it apart" of the post): fine-tune zoo-style networks on CIFAR-10.

A baseline with the same prior knowledge as the denoiser and the same averaging as the tuned latent optimization:
16 networks are trained on random zoo tasks from CIFAR-100 classes 0..79 by the very code that makes the zoo
(make_zoo.make_shard: latent optimization, 4,000 steps), then each is fine-tuned on CIFAR-10 with Adam on the weights at
a constant step. The last layer is either new and random (ft) or first fitted as a linear classifier on the frozen
features (lpft; that fit is not counted in the steps, in favour of the baseline). Accuracy is measured at the current
point and at a running mean of the weights with coefficient 0.99. Seeds 3001-3016, as the other controls; steps to 66 %
are medians over the runs on the held-out training images and on the test images, accuracy is the mean over the runs
on the test images. The last rows ("latent") start the tuned baseline itself from the same networks: Adam on the latent
vectors, accuracy at the running mean 0.98 of the latents. Training and checks in bfloat16 (weights and Adam state in float32), as in make_zoo.py.

This program keeps, unchanged, the functions of the original program that this control needs.

    python src/pretrained_finetune.py
Output: one line per (last layer, Adam step, averaging), results/pretrained_finetune.json
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from latent import decode, encode, load_theta, shell
from tasks import SmallCNN, benchmark_cifar10, benchmark_cifar10_val, forward_many

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
BATCH = 128
EVAL_EVERY = 10
SHELL_STEPS = 1500  # as in Theta's notebook: for the first 1,500 steps the latent vectors are put back on the sphere


def lr_factor(step, K, cosine):
    """Step multiplier at step = 1..K: 1, or a cosine decay to zero at the end of the run; cosine is [networks] of 0/1."""
    decay = 0.5 * (1 + math.cos(math.pi * (step - 1) / K))
    return 1 - cosine * (1 - decay)


def init_head(seeds, device):
    """A new last layer (the usual PyTorch initialization of nn.Linear(32, 10)) for every seed."""
    heads = []
    for seed in seeds:
        torch.manual_seed(seed)
        heads.append({name: p.detach().to(device) for name, p in torch.nn.Linear(32, 10).named_parameters()})
    return {f"fc.8.{name}": torch.stack([h[name] for h in heads]) for name in heads[0]}


def features(w, x):
    """Features before the last layer [images, networks, 32] of a batch of networks on the same images.

    All networks see the same images, so the first layer is one convolution with the outputs of all networks and the
    others are grouped convolutions (a group is a network); this way the images are not copied per network as with vmap.
    """
    nets, images = w["fc.0.weight"].shape[0], x.shape[0]
    h = F.conv2d(x, w["fc.0.weight"].flatten(0, 1), w["fc.0.bias"].flatten(), stride=2).relu()
    h = F.conv2d(h, w["fc.2.weight"].flatten(0, 1), w["fc.2.bias"].flatten(), padding=1, groups=nets).relu()
    h = F.conv2d(h, w["fc.4.weight"].flatten(0, 1), w["fc.4.bias"].flatten(), padding=1, groups=nets).relu()
    return h.mean((2, 3)).view(images, nets, 32)


@torch.no_grad()
def accuracy(w, x, y, chunk=1000):
    """Accuracy of every network of the batch in percent on the images x (bfloat16)."""
    correct = 0
    for i in range(0, len(y), chunk):
        with torch.autocast("cuda", torch.bfloat16):
            h = features(w, x[i:i + chunk])
            logits = torch.einsum("bnc,nkc->nbk", h, w["fc.8.weight"]) + w["fc.8.bias"][:, None]
        correct = correct + (logits.argmax(-1) == y[i:i + chunk]).sum(1)
    return 100 * correct / len(y)


def batch_loss(network, weights, x, labels):
    """Sum over the networks of the mean loss on their own mini-batch; the network in bfloat16, the loss in float32."""
    with torch.autocast("cuda", torch.bfloat16):
        logits = forward_many(network, weights, x)
    return F.cross_entropy(logits.float().flatten(0, 1), labels.flatten(), reduction="none").view(len(labels), -1).mean(1).sum()


compiled_loss = torch.compile(batch_loss)


def run(network, data, runs, K, eval_x, eval_y, latent=None, eval_every=EVAL_EVERY, also=None, stop_at=None, average=0.0):
    """A batch of runs of length K; returns the accuracy on (eval_x, eval_y) every eval_every steps
    [K / eval_every, runs] and the final weights.

    runs: {"start": dict of initial weights [runs, ...], "lr": [runs], "cosine": [runs] of 0/1,
           "wd": [runs] - AdamW weight decay (missing or 0 - plain Adam),
           "seed": [runs] - the seed of the run (equal seeds get equal mini-batches)}.
    latent: None - Adam on the weights; otherwise Adam on the latent vectors on the sphere, latent = theta (the authors'
    shell method).
    also: second images (x, y) to check - then their curve is returned third (otherwise None).
    stop_at: accuracy threshold; the run stops before K once, in every block of 10 consecutive runs (one setting on 10
    seeds), at least 6 runs reached the threshold on all checked images (the median is known).
    average > 0: accuracy is measured not at the current point but at a running mean of the trajectory with this
    coefficient (the mean starts at the starting point; Adam itself is unchanged), like the averaging of the tuned
    latent optimization.
    """
    x_train, y_train = data
    device = x_train.device
    names = list(runs["start"])
    shapes = {name: runs["start"][name].shape[1:] for name in names}
    nets = len(runs["lr"])
    if latent is None:
        param = torch.cat([runs["start"][name].flatten(1) for name in names], 1).clone()

        def weights(p):
            parts = p.split([math.prod(shapes[n]) for n in names], 1)
            return {n: part.view(nets, *shapes[n]) for n, part in zip(names, parts)}
    else:
        from make_zoo import fast_decoder
        fast = fast_decoder(latent)  # the same as decode under bfloat16, without recomputing the parts independent of z
        param = shell(encode(latent, runs["start"]))
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            start = fast(shell(param))
        base = {n: runs["start"][n] - start[n].float() for n in names}

        def weights(p):
            with torch.autocast("cuda", torch.bfloat16):
                decoded = fast(shell(p))
            return {n: base[n] + decoded[n].float() for n in names}

    # Mini-batches: every seed has its own permutation of the training images per epoch (as in baseline.py), shared by
    # its runs.
    seeds = sorted(set(runs["seed"]))
    row = torch.tensor([seeds.index(s) for s in runs["seed"]], device=device)
    generator = torch.Generator(device=device).manual_seed(seeds[0])
    view = (-1,) + (1,) * (param.dim() - 1)
    lr = torch.tensor(runs["lr"], device=device).view(view)
    cosine = torch.tensor(runs["cosine"], device=device, dtype=torch.float32).view(view)
    wd = torch.tensor(runs.get("wd", [0.0] * nets), device=device).view(view)
    m, v = torch.zeros_like(param), torch.zeros_like(param)
    mean = param.detach().clone()
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    curve, curve_also, used, order = [], [], len(y_train), None
    for step in range(1, K + 1):
        if used + BATCH > len(y_train):
            order = torch.rand(len(seeds), len(y_train), generator=generator, device=device).argsort(1)[row]
            used = 0
        images = order[:, used:used + BATCH]
        used += BATCH
        param.requires_grad_()
        grad, = torch.autograd.grad(compiled_loss(network, weights(param), x_train[images], y_train[images]), param)
        with torch.no_grad():
            param = param.detach()
            m.lerp_(grad, 1 - beta1)
            v.lerp_(grad * grad, 1 - beta2)
            step_lr = lr * lr_factor(step, K, cosine)
            param -= step_lr * wd * param  # AdamW; does nothing at wd = 0
            param -= step_lr * (m / (1 - beta1 ** step)) / ((v / (1 - beta2 ** step)).sqrt() + eps)
            if latent is not None and step <= SHELL_STEPS:
                param = shell(param)
            if average:
                mean.lerp_(param, 1 - average)
            if step % eval_every == 0:
                w = weights(mean if average else param)
                curve.append(accuracy(w, eval_x, eval_y))
                if also is not None:
                    curve_also.append(accuracy(w, *also))
        if stop_at is not None and step % 500 == 0:
            seen = torch.stack(curve).max(0).values >= stop_at
            if also is not None:
                seen &= torch.stack(curve_also).max(0).values >= stop_at
            if (seen.view(-1, 10).sum(1) >= 6).all():
                break
    with torch.no_grad():
        final = {n: w.detach() for n, w in weights(param).items()}
    return torch.stack(curve).cpu(), final, (torch.stack(curve_also).cpu() if also is not None else None)


def first_crossing(curve, threshold, every=EVAL_EVERY):
    """The step of the first check with accuracy at or above the threshold, for every run; infinity if never."""
    hit = curve >= threshold
    step = (hit.float().argmax(0) + 1.0) * every
    return torch.where(hit.any(0), step, torch.tensor(math.inf))


def median(x):
    """Median as in baseline.py: the mean of the two middle values; infinity if half of the runs never got there."""
    x = x.sort().values
    return 0.5 * (x[(len(x) - 1) // 2] + x[len(x) // 2]).item()


def fit_probe(f_train, y_train, f_val, y_val, f_test, y_test, penalties=(0.0, 1e-4, 1e-3, 1e-2)):
    """A linear classifier on frozen features [networks, images, 32], trained to convergence (L-BFGS on the whole
    training set); the weight-norm penalty is chosen by the median accuracy on the held-out images.

    Features are standardized on the training images; returns the accuracies and the last layer converted back to the
    original scale of the features (to put it into the network for "classifier first, then fine-tuning").
    """
    mean, std = f_train.mean(1, keepdim=True), f_train.std(1, keepdim=True) + 1e-6
    norm = lambda f: (f - mean) / std
    a, av, at = norm(f_train), norm(f_val), norm(f_test)
    nets = a.shape[0]
    best = None
    for penalty in penalties:
        W = torch.zeros(nets, 10, 32, device=a.device, requires_grad=True)
        b = torch.zeros(nets, 10, device=a.device, requires_grad=True)
        opt = torch.optim.LBFGS([W, b], lr=1, max_iter=500, tolerance_grad=1e-7, tolerance_change=1e-10,
                                history_size=50, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            logits = torch.einsum("nic,nkc->nik", a, W) + b[:, None]
            loss = F.cross_entropy(logits.flatten(0, 1), y_train.expand(nets, -1).flatten(), reduction="none").view(nets, -1).mean(1)
            loss = (loss + penalty * W.pow(2).sum((1, 2))).sum()
            loss.backward()
            return loss
        opt.step(closure)
        with torch.no_grad():
            acc = lambda f, y: 100 * ((torch.einsum("nic,nkc->nik", f, W) + b[:, None]).argmax(-1) == y).float().mean(1)
            val, test = acc(av, y_val), acc(at, y_test)
        if best is None or median(val.cpu()) > median(best["val"].cpu()):
            scale = std.squeeze(1)[:, None, :]  # [networks, 1, 32]
            head = {"fc.8.weight": (W / scale).detach(), "fc.8.bias": (b - (W * mean.squeeze(1)[:, None, :] / scale).sum(-1)).detach()}
            best = {"penalty": penalty, "val": val, "test": test, "head": head}
    return best


def all_features(w, x, chunk=2000):
    with torch.no_grad():
        return torch.cat([features(w, x[i:i + chunk]).float() for i in range(0, len(x), chunk)]).transpose(0, 1)


def group_nets(theta, network, device, count):
    """count networks on tasks from classes 0..79, made by the code of the zoo (make_zoo.make_shard: latent
    optimization, weights = base + decode(z), 4,000 steps); the weights are a dict with a leading axis of networks."""
    from make_zoo import load_pool, make_shard, make_step, unflatten
    data100 = load_pool("train", device)
    step_fn, fast = make_step(theta, network, data100)
    shard = make_shard(theta, network, data100, step_fn, fast, "train", count + 4, 4000, 3_000_000, count + 4)
    z, base = shard["z"][:count].float().to(device), shard["base"][:count].float().to(device)
    with torch.no_grad():
        weights = {n: w + b for (n, w), b in zip(decode(theta, z).items(), unflatten(theta, base).values())}
    print(f"networks on tasks from classes 0..79 (as the zoo): accuracy on their own tasks "
          f"{shard['accuracy'][:count].median():.1f} % (median over {count})", flush=True)
    return weights, {"cifar100_task_accuracy": shard["accuracy"][:count].tolist(), "seed": 3_000_000,
                     "dropped": shard["meta"]["dropped"]}


def averaged_finetune(network, data, val, test, device, seeds=tuple(range(3001, 3017)), K=4000):
    """Fine-tuning of zoo networks on CIFAR-10 with Adam on the weights at a constant step (see the module docstring)."""
    seeds = list(seeds)
    theta = load_theta(network, "theta-200M", device)
    nets, info = group_nets(theta, network, device, len(seeds))
    (x_train, y_train), (x_val, y_val), (x_test, y_test) = data, val, test
    f = [all_features(nets, x) for x in (x_train, x_val, x_test)]
    probe = fit_probe(f[0], y_train, f[1], y_val, f[2], y_test)
    body = {n: w for n, w in nets.items() if not n.startswith("fc.8")}
    heads = {"ft": init_head(seeds, device), "lpft": probe["head"]}
    blocks = [(head, lr) for head in ("ft", "lpft") for lr in (0.003, 0.01, 0.02, 0.03)]  # at 0.001 no run reaches 66 %
    start = {n: torch.cat([{**body, **heads[head]}[n] for head, _ in blocks]) for n in nets}
    runs = {"start": start, "lr": [lr for _, lr in blocks for _ in seeds], "cosine": [0.0] * (len(seeds) * len(blocks)),
            "seed": seeds * len(blocks)}
    result = {"pretraining": info, "probe_test_median": median(probe["test"].cpu())}
    print("last layer | Adam step | averaging | to 66 %: held-out images (reached) / test images (reached) | "
          "accuracy after 300 / 1,000 / 2,000 / 3,000 steps", flush=True)
    for average in (0.0, 0.99):
        curve, _, curve_val = run(network, data, runs, K, x_test, y_test, also=(x_val, y_val), average=average)
        for j, (head, lr) in enumerate(blocks):
            c, cv = (part[:, len(seeds) * j:len(seeds) * (j + 1)] for part in (curve, curve_val))
            steps, steps_val = first_crossing(c, 66.0), first_crossing(cv, 66.0)
            marks = [c[mark // EVAL_EVERY - 1].mean().item() for mark in (300, 1000, 2000, 3000)]
            result[f"{head} {lr:g} {average:g}"] = {
                "val_median": median(steps_val), "val_reached": int((~steps_val.isinf()).sum()),
                "test_median": median(steps), "test_reached": int((~steps.isinf()).sum()), "accuracy": marks,
                "test_steps": [None if math.isinf(x) else int(x) for x in steps.tolist()]}
            print(f"{head:4s} | {lr:<5g} | {average:<4g} | {median(steps_val):5.0f} ({int((~steps_val.isinf()).sum())}) / "
                  f"{median(steps):5.0f} ({int((~steps.isinf()).sum())}) | " + " / ".join(f"{a:.1f}" for a in marks), flush=True)
    # The same start for the tuned baseline itself: Adam on the latent vectors (the first 1,500 steps on the sphere),
    # accuracy at the running mean 0.98 of the latents. Its tuned step from a random start is 0.05.
    blocks = [(head, lr) for head in ("ft", "lpft") for lr in (0.03, 0.05, 0.08)]
    start = {n: torch.cat([{**body, **heads[head]}[n] for head, _ in blocks]) for n in nets}
    runs = {"start": start, "lr": [lr for _, lr in blocks for _ in seeds], "cosine": [0.0] * (len(seeds) * len(blocks)),
            "seed": seeds * len(blocks)}
    curve, _, curve_val = run(network, data, runs, K, x_test, y_test, latent=theta, also=(x_val, y_val), average=0.98)
    for j, (head, lr) in enumerate(blocks):
        c, cv = (part[:, len(seeds) * j:len(seeds) * (j + 1)] for part in (curve, curve_val))
        steps, steps_val = first_crossing(c, 66.0), first_crossing(cv, 66.0)
        marks = [c[mark // EVAL_EVERY - 1].mean().item() for mark in (300, 1000, 2000, 3000)]
        result[f"latent {head} {lr:g} 0.98"] = {
            "val_median": median(steps_val), "val_reached": int((~steps_val.isinf()).sum()),
            "test_median": median(steps), "test_reached": int((~steps.isinf()).sum()), "accuracy": marks,
            "test_steps": [None if math.isinf(x) else int(x) for x in steps.tolist()]}
        print(f"{head:4s} | latent {lr:<5g} | 0.98 | {median(steps_val):5.0f} ({int((~steps_val.isinf()).sum())}) / "
              f"{median(steps):5.0f} ({int((~steps.isinf()).sum())}) | " + " / ".join(f"{a:.1f}" for a in marks), flush=True)
    return result


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()  # no options; --help prints the description
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    device = "cuda"
    x_train, y_train, x_test, y_test = benchmark_cifar10(device)
    val, test = benchmark_cifar10_val(device), (x_test, y_test)
    network = SmallCNN().to(device)
    data = (x_train, y_train)
    began = time.time()
    result = averaged_finetune(network, data, val, test, device)
    (RESULTS / "pretrained_finetune.json").write_text(json.dumps(result, indent=1, default=str))
    print(f"saved: {RESULTS / 'pretrained_finetune.json'}; {(time.time() - began) / 60:.1f} min", flush=True)

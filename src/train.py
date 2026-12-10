"""Training the denoiser of the diffusion optimizer, with the task gradient at a noisy point.

The zoo zoo/train (written by make_zoo.py) gives, for every network, the latent vectors a = shell(encode(w0)) of its
initialization, its final latent vectors u, and base = w0 - decode(a). The diffusion variable is x_0 = (u - a - m) / d;
m and d are the mean and spread of the offset u - a per coordinate, computed once at the first start and kept in the
checkpoint. One training step on a batch of networks:
  t = r^p, r uniform on [0, 1] (p > 1 shifts towards low noise);  x_t = alpha(t) x_0 + sigma(t) eps; the schedule is
  cosine or a table from --schedule (diffusion.schedule; for example one aligned with the course of the Adam loss,
  where alpha = 0 at t = 1 and the noise is small), kept in the checkpoint; with a table schedule m = 0, that is
  x_0 = (u - a) / d and z = a + alpha (u - a) + d sigma eps: at alpha = 0 the network is the initialization w0 with
  small noise (at the point a + m the network is broken, with a loss of about 12);
  the gradient of the task loss and the batch loss on 128 CIFAR-100 training images of the network's task
  (benchmark.diffusion_gradient) at the gradient point: --gradient-point noisy puts it at x_t itself (weights
  base + decode(shell(a + m + d x_t))); estimate puts it at the clean estimate x0_hat that the denoiser gives without
  the gradient (one more pass without backpropagation); in 10 % of the examples the gradient and the loss are switched
  off;
  the denoiser sees x_t, the gradient, the gradient point, a, the chunk places, t and the loss, and predicts
  v = (alpha eps - sigma x_0) / sqrt(alpha^2 + sigma^2) for any schedule (diffusion.clean_estimate); the loss is the
  mean squared error of this output; with --function-weight lambda > 0 it adds lambda * mean of w(t) * the task loss
  of the network at the clean estimate x0_hat on a fresh batch (the gradient flows through the decoder into the
  denoiser); w = alpha(t)^2 for the cosine schedule and 1 for a table schedule: there the output must be a working
  network at any t.

Own states (--own-states, a share of the batch, default 0): this share of the batch is not noisy solutions but states
of chains that the model runs itself as an optimizer (diffusion.optimize). A chain: the initialization w0 of a zoo
network (latent vectors a and base), a task that is a new random one from the training classes every time (so it
cannot be memorized from a), and the state y, the network itself without noise, starting at y = -m / d (z = a). At a
training step the gradient and the batch loss at y are computed for the state; the noise level t comes from the loss
(the clock loss_clock: at which t the noisy solutions of the zoo have this loss), or with --evidence k0 from the number
of chain steps taken (sigma^2 decreases as k0 / (k0 + k), diffusion.level_from_steps); the input is alpha(t) y; the
loss of the example is the task loss of the network at the estimate x0_hat on a fresh batch (there is no mean squared
error: such a state has no target); the new state of the chain is this estimate, so the training pass itself makes
the chain step. There are POOL_ROUNDS times more chains than enter the batch, and the batch goes over them in turn; a
chain has a random length from 30 to 1000 steps, after which it starts again with another zoo network and another
task. Chains are not kept in the checkpoint (after resumption they start again); the clocks are kept.
With --waypoint D an own state does have a target: the mean position of a teacher (Adam with a tuned step) over the
second half of D steps from this state; the loss is the relative error of the step to this target, with no unrolling
(waypoint_chains).
With --memory the denoiser has a fifth chunk input, a memory of the chain's past gradients: the Adam step direction
computed from them (diffusion.adam_direction; zeros for noisy solutions and for trajectory states).
With --adam-step ("Adam plus a correction") the chain state is shifted, before the denoiser pass, by one step of the
authors' Adam (0.03 on the latent vectors along the same Adam direction); the shifted point is the input, the gradient
point stays y; diffusion.optimize steps the same way.
With --step-floor the own chain step is never shorter than the Adam step: if the estimate x0_hat is closer to the
state than a step of the authors' Adam, the step is stretched to that size (diffusion.not_shorter); the loss is taken
at the point after the stretched step, which is also the new state.
With --judge-unseen the loss of an own state is computed on images of the task that the optimizer never sees (the
test part of CIFAR-100 for the same classes), not on the images the gradient batches come from: otherwise memorizing
the task's images pays off.
With --unroll K own chains do not enter the common batch: each drawn chain makes K steps in a row, the loss is the
mean over the K states, and the gradient of the loss of a late state flows back through all earlier steps of the chain
(unrolled_chains): so a step is judged not only by the state right after it but by what comes of it tens of steps
later. The judge of a state is the batch whose gradient is the input of the next step. With --judge-readout what is
judged is not the state but the result network of the step, the average of the chain's states with coefficient
--state-average, on a separate batch: the loss of the state itself grows with the size of the step, and a target based
on it teaches damping the step rather than moving along the valley. With --judge-unseen the judge of the unrolling
uses images of the task that the optimizer does not see.
Memory does not depend on K (the graph of each step is rebuilt during the backward pass); the time of a training step
grows as K; --own-states 0.0625 with batch 256 means 16 chains. In the journal own_state_loss is the mean batch loss
at the states of the unrolling before each step, own_estimate_loss the one at its last state. With --state-average
beta the result network of a step at the checks is a weighted average of the chain's states (diffusion.running_mean),
not the state itself.
With --path-starts q a share q of new chains starts not from the initialization on a random task but from a random
point of the Adam trajectory of a zoo network on its own task (needs a zoo with the field path): so the model also
sees late states that its own chains reach only slowly; the memory of such a chain is empty.
Checks with --own-states > 0: instead of the reverse process from noise, the optimizer from w0 (network quality after
30, 100, 300 and 1000 steps in the quick check, OPTIMIZER_STEPS; 300 and 1000 steps in final/).
States from the Adam trajectory (--path-states, a share of the batch, default 0; needs a zoo with the field path, for
example zoo/train_path: points shell(z) of the network's Adam run every 125 steps, path[0] = a, path[-1] = z): a random
point p of the network's path other than the first (the initialization) and the last; the example is built like an own
state: y = (path[p] - a - m) / d, the gradient and the batch loss of its task at y, the noise level from the clock,
input alpha(t) y, gradient point y; the loss of the example is the mean square (x0_hat - x_0)^2 to the final solution
of the same network x_0 = (z - a - m) / d (in the space of x0_hat: the target v of such a state would be large) plus
the task loss of the network at the estimate x0_hat on a fresh batch. The checks are as for own states. Order in the
batch: first the noisy solutions, then the own states, then the trajectory states.
AdamW, learning-rate warmup, gradient norm clipped at 1, a moving average of the weights with 0.9999; every check uses
the moving average.

The journal runs/<run>/journal.txt has lines "# name: value" and "step N | name: value | ...": every 100 steps the loss
and the speed (time/denoiser_step_ms includes the network-quality term too); every --check-every steps, on fixed sets
of training and held-out networks, the error of v and the quality of the network (loss, accuracy) at the estimate
x0_hat with and without the gradient, at x_t and at the target x_0, per noise level, and the quality of the network at
the end of the reverse process from pure noise (100 steps) on the same networks; every --final-minutes minutes the
group final/, the authors' setting on CIFAR-10 against Adam (benchmark.final_numbers); after --first-compare-hours and
then every --compare-hours hours the full comparison (benchmark.compare), the figure
runs/<run>/figures/compare_<step>.png and a snapshot of the moving average runs/<run>/ema_<step>.pt. A checkpoint
runs/<run>/checkpoint.pt every 30 minutes; starting again with the same --run resumes from it. The zoo is reread every
--reload-every steps. Needs the reference curves of seeds 1001-1010:
    python src/baseline.py --first-seed 1001 --methods weights shell --full --steps 10000

    python src/train.py --run main
    python src/train.py --run size300 --size 300 --hours 120
"""
import argparse
import copy
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from benchmark import (BATCH, compare, diffusion_gradient, final_numbers, latent_point, load_benchmark, network_weights,
                       reference_curves, task_loss, time_grid, unflatten)
from diffusion import (ADAM_STEP, Denoiser, adam_direction, blind_estimate, clean_estimate, level_from_loss, level_from_steps,
                       no_moments, not_shorter, optimize,
                       running_mean,
                       sample, schedule, state_input)
from tasks import TRAIN_POOL, draw_coarse_tasks, draw_group_tasks, forward_many, group_task_batch

ROOT = Path(__file__).resolve().parents[1]

SIZES = {30: dict(width=512, depth=10, heads=8), 85: dict(width=768, depth=12, heads=12),
         300: dict(width=1024, depth=24, heads=16)}  # millions of parameters -> width, layers, heads
LEVELS = (0.1, 0.3, 0.5, 0.7, 0.9)  # noise levels t of the quick check
FIXED = 512  # networks in the fixed sets of the quick check
EVAL_IMAGES = 512  # images of its task per network for checking the network in the quick check
SAMPLED = 256  # for this many first networks of a fixed set the quick check runs the reverse process from noise
SAMPLE_STEPS = 100  # its length
CHECKPOINT_MINUTES = 30
SCALE_FLOOR = 0.1  # the spread of a coordinate is at least this share of its median: never divide by almost zero
# Adam step of the teacher (--waypoint): the best constant step of the authors' method with averaging
TEACHER_STEP = 0.05
POOL_ROUNDS = 4  # there are this many times more own chains than enter the batch: a chain steps once in 4 steps
CHAIN_STEPS_LEAST = 30  # length of an own chain: from this to --chain-steps, uniform on a log scale
OPTIMIZER_STEPS = (30, 100, 300, 1000)  # after this many optimizer steps the quick check measures the network

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--run", required=True, help="name of the run: folder runs/<run>")
parser.add_argument("--size", type=int, default=30, choices=sorted(SIZES), help="millions of denoiser parameters")
parser.add_argument("--batch", type=int, default=256, help="networks per batch")
parser.add_argument("--lr", type=float, default=2e-4)
parser.add_argument("--warmup", type=int, default=2000)
parser.add_argument("--function-weight", type=float, default=0.0,
                    help="lambda: add lambda * mean alpha(t)^2 * task loss of the network at the clean estimate x0_hat "
                         "on a fresh batch")
parser.add_argument("--gradient-off", type=float, default=0.1,
                    help="share of examples with the task gradient switched off; 1: the denoiser learns entirely "
                         "without the gradient (for src/through_denoiser.py, which needs only this estimate), and the "
                         "gradient is not computed")
parser.add_argument("--gradient-point", default="noisy", choices=("noisy", "estimate"),
                    help="where the task gradient is computed: at x_t or at the clean estimate x0_hat made without the "
                         "gradient")
parser.add_argument("--own-states", type=float, default=0.0,
                    help="share of the batch made of states of the model's own optimizer chains (loss: network quality "
                         "at the estimate)")
parser.add_argument("--memory", action="store_true",
                    help="denoiser input 'memory of past gradients' for own states (diffusion.adam_direction)")
parser.add_argument("--adam-step", action="store_true",
                    help="before the denoiser pass an own state is shifted by one step of the authors' Adam")
parser.add_argument("--step-floor", action="store_true", help="own chain step is at least the authors' Adam step")
parser.add_argument("--judge-unseen", action="store_true",
                    help="the loss of an own state is computed on images of the task that the optimizer does not see")
parser.add_argument("--judge-readout", action="store_true",
                    help="in the unrolling, judge not the state itself but the result network of the step, the average "
                         "of the chain's states with coefficient --state-average (what the checks measure); otherwise "
                         "the target rewards damping the step size")
parser.add_argument("--unroll", type=int, default=1,
                    help="an own chain makes this many steps in a row and the gradient of the loss flows back through "
                         "all of them (1: one step in the common batch)")
parser.add_argument("--clock-power", type=float, default=1.0,
                    help="power p of the clock: the noise level t of a state (from the batch loss) is replaced by "
                         "T (t / T)^p, T being the top level of the clock. Each optimizer step pulls the state in by "
                         "about sigma^2; p > 1 keeps the level of the first steps and lowers the level of late steps, "
                         "so the memory of the state is longer")
parser.add_argument("--chain-classes", type=int, default=None, choices=(1, 2, 4, 8),
                    help="how many CIFAR-100 classes form one label in the tasks of own chains; by default random from "
                         "1, 2, 4, 8. With 8 a task has 40 000 training images, like CIFAR-10: over 3 000 steps a "
                         "chain sees them about 10 times and does not memorize them; with 1, 5 000 images, about 80 "
                         "times")
parser.add_argument("--evidence", type=float, default=None,
                    help="k0: the noise level of a chain state comes not from the batch loss but from the number of "
                         "steps taken k, sigma_k^2 = sigma_0^2 k0 / (k0 + k) (diffusion.level_from_steps); sigma_0 is "
                         "the level of the measured clock at loss ln 10 (initialization of a ten-class task). The "
                         "clock power and floor have no effect")
parser.add_argument("--waypoint", type=int, default=0,
                    help="D: instead of unrolling, the own chain step learns from the target 'a point further along "
                         "the trajectory', the mean position of the teacher (Adam with step TEACHER_STEP) over the "
                         "second half of D steps from the same state (waypoint_chains). --unroll is then the number of "
                         "chain steps per update")
parser.add_argument("--own-adam", type=float, default=None,
                    help="Adam on top of the model's predictions (in the unrolling and in the checks; "
                         "diffusion.optimize, own_adam): the offset from the estimate, y - x0_hat, enters Adam instead "
                         "of the gradient; Adam sets the step length, with a step in units of the authors' step 0.03 "
                         "(for example 1.67 means step 0.05); the model sets the direction. The model makes the step "
                         "itself while its step is longer than the Adam step. Without --adam-step")
parser.add_argument("--own-adam-pinned", action="store_true",
                    help="with --own-adam: the step length is exactly the length of the Adam step from the gradients "
                         "(step * size of the Adam direction), the direction is a moving average of the model's "
                         "predictions with coefficient 0.9, without per-coordinate normalization. Inconsistent "
                         "predictions cannot shorten such a step")
parser.add_argument("--chain-coarse", action="store_true",
                    help="tasks of own chains are labels from the coarse categories of CIFAR-100 "
                         "(tasks.draw_coarse_tasks: three similar classes per label, 15 thousand images) rather than "
                         "random unions of classes: natural concepts, like the labels of CIFAR-10")
parser.add_argument("--clean-gradient", type=int, default=0,
                    help="N: together with --own-adam, instead of unrolling, the prediction of an own chain learns "
                         "from the target 'gradient at the same point over N batches' (clean_gradient_chains): the "
                         "loss is 1 - cosine between the predicted offset y - x0_hat and this gradient. Adam on top of "
                         "the predictions then follows a gradient cleaned of batch noise; the target has no horizon. "
                         "--unroll is the number of chain steps per update")
parser.add_argument("--beyond", type=float, default=0.0,
                    help="correction for the truncated horizon of the unrolling: the derivative of the loss beyond the "
                         "window with respect to the last state of the window is taken as this number of steps times "
                         "the gradient of the loss at the mean state of the window (unrolled_chains). Without it a "
                         "window of 64 steps teaches shortening the step: the window sees the noise of a step at once "
                         "but not the benefit of moving along flat directions")
parser.add_argument("--innovation", action="store_true",
                    help="the own chain step (in the unrolling and in the checks) is not the estimate x0_hat itself "
                         "but the input point plus what the gradient contributed to the estimate: the estimate with "
                         "the gradient minus the estimate without it (diffusion.optimize). The pull towards a likely "
                         "point, shared by both estimates, cancels")
parser.add_argument("--lever-weight", action="store_true",
                    help="with --evidence: the weight of the loss of an unrolling step grows as 1 / sigma of the "
                         "step's level, sqrt(1 + k / k0). The model's output enters the step multiplied by sigma, and "
                         "without the weight the learning signal of late steps is weaker than that of early steps by "
                         "the same factor")
parser.add_argument("--check-clock-power", type=float, default=None,
                    help="clock power at the checks, if it differs from training (--clock-power): training on the "
                         "measured clock, checks on a clock with a lowered level of late steps")
parser.add_argument("--clock-floor", type=float, default=0.0,
                    help="share f: the clock level after the power is at least f t (the model's correction at late "
                         "steps remains)")
parser.add_argument("--chain-steps", type=int, default=1000,
                    help="largest length of an own chain (lengths from 30 to it, uniform on a log scale)")
parser.add_argument("--state-average", type=float, default=0.0,
                    help="at the checks the result network of a step is a weighted average of the states with this "
                         "coefficient (0: the state itself)")
parser.add_argument("--path-starts", type=float, default=0.0,
                    help="share of own chains that start from a point of the Adam trajectory of a zoo network (a zoo "
                         "with the field path)")
parser.add_argument("--path-states", type=float, default=0.0,
                    help="share of the batch made of Adam trajectory points (needs a zoo with the field path, for "
                         "example zoo/train_path)")
parser.add_argument("--schedule", default=None,
                    help="schedule file {t, alpha, sigma} (101 grid points), path relative to the repository root; "
                         "without it, cosine")
parser.add_argument("--t-power", type=float, default=1.0, help="t = u^p; p > 1 gives more examples at low noise")
parser.add_argument("--hours", type=float, default=168, help="total hours of training, resumptions included")
parser.add_argument("--max-step", type=int, default=0,
                    help="stop after this training step and save the checkpoint (0: no limit; resumptions included)")
parser.add_argument("--check-every", type=int, default=2000)
parser.add_argument("--final-minutes", type=float, default=60, help="how often to compute final/ (authors' setting)")
parser.add_argument("--first-compare-hours", type=float, default=1.0)
parser.add_argument("--compare-hours", type=float, default=12.0)
parser.add_argument("--reload-every", type=int, default=1000)
parser.add_argument("--zoo", default="zoo/train")
parser.add_argument("--heldout", default="zoo/heldout")
parser.add_argument("--backbone", default="theta-200M")
args = parser.parse_args()
KEYS = ("z", "z_start", "base", "groups", "k")  # fields of a batch of networks; with --path-states also state = path[p]
WITH_PATH = args.path_states > 0 or args.path_starts > 0  # trajectory points of the zoo networks are needed
STORED = KEYS + ("path",) * WITH_PATH  # zoo fields kept in CPU memory

device = "cuda"
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
folder = ROOT / "runs" / args.run
(folder / "figures").mkdir(parents=True, exist_ok=True)
journal = folder / "journal.txt"


def note(name, value):
    """A journal line "# name: value"."""
    line = f"# {name}: {value}"
    with journal.open("a") as output:
        output.write(line + "\n")
    print(line, flush=True)


def metrics(step, **values):
    """A journal line "step N | name: value | ...", values rounded to 8 significant digits."""
    values = {name: value if isinstance(value, int) else float(f"{float(value):.8g}") for name, value in values.items()}
    line = f"step {step:6d} | " + " | ".join(f"{name}: {value}" for name, value in values.items())
    with journal.open("a") as output:
        output.write(line + "\n")
    print(line, flush=True)


note("Status", "running")
for name, value in vars(args).items():
    note(name, value)

bench = load_benchmark(args.backbone, device)
theta, network, place = bench["theta"], bench["network"], bench["place"]
by_class = bench["cifar100"]["by_class"]
# Images the optimizer never sees are the test part of CIFAR-100; in the common image table they follow the training
# ones.
unseen_by_class = len(bench["cifar100"]["train"][0]) + bench["cifar100"]["test_by_class"]
x100 = torch.cat([bench["cifar100"]["train"][0], bench["cifar100"]["test"][0]])
note("cifar100_excluded_near_duplicates", bench["cifar100"]["excluded"])


def load_zoo(path, zoo, fields=KEYS):
    """Read the new shard_*.pt files of the zoo (they are written by renaming, so a file is always whole);
    fields: which fields to keep (the training zoo keeps STORED, the held-out zoo KEYS).

    The zoo stays in CPU memory (up to ~50 GB by the end of a week); only the drawn batch goes to the GPU.
    """
    new = [p for p in sorted((ROOT / path).glob("shard_*.pt")) if p.name not in zoo["files"]]
    for p in new:
        shard = torch.load(p, map_location="cpu")
        zoo["files"].append(p.name)
        zoo["parts"].append({key: shard[key] for key in fields if key not in ("groups", "k")} |
                            {key: shard[key].long() for key in ("groups", "k")})
    if new:
        zoo.update({key: torch.cat([part[key] for part in zoo["parts"]]) for key in fields})
        zoo["parts"] = [{key: zoo[key] for key in fields}]
        zoo["size"] = len(zoo["z"])
    return len(new)


def shift_statistics(zoo, chunk=4096):
    """Mean m and spread d of the offset u - a per coordinate [126, 128]; d is at least SCALE_FLOOR of its median."""
    total, square, count = 0.0, 0.0, 0
    for i in range(0, zoo["size"], chunk):
        shift = zoo["z"][i:i + chunk].to(device).float() - zoo["z_start"][i:i + chunk].to(device).float()
        total, square, count = total + shift.sum(0), square + shift.pow(2).sum(0), count + len(shift)
    mean = total / count
    scale = (square / count - mean ** 2).clamp(min=0).sqrt()
    return {"mean": mean, "scale": scale.clamp(min=SCALE_FLOOR * scale.median())}


def noised(nets, t, eps):
    """For a batch of networks: the clean x_0, the noisy x_t, the latent vectors a, the target of the denoiser output
    v = (alpha eps - sigma x_0) / sqrt(alpha^2 + sigma^2) (the inverse of diffusion.clean_estimate), and alpha and sigma
    of shape [networks, 1, 1]."""
    a = nets["z_start"].float()
    x0 = (nets["z"].float() - a - shift["mean"]) / shift["scale"]
    alpha, sigma = (s[:, None, None] for s in schedule(t, table))
    return {"x0": x0, "x_t": alpha * x0 + sigma * eps, "a": a,
            "target": (alpha * eps - sigma * x0) / (alpha ** 2 + sigma ** 2).sqrt(), "alpha": alpha, "sigma": sigma}


def bound(denoiser, a):
    """The denoiser with the latent vectors a and the chunk places filled in, in bf16, in the form that
    diffusion.sample expects: predict(x, t, grad, loss, use_grad, point)."""
    def predict(x, t, grad, loss, use_grad, point, momentum=None):
        with torch.autocast("cuda", torch.bfloat16):
            return denoiser(x, t, grad, loss, a, place, use_grad, point, momentum).float()
    return predict


def anchor_point(like):
    """The diffusion variable at which the latent point equals the reference one: x = -m / d (z = a + m + d x = a)."""
    return (-shift["mean"] / shift["scale"]).expand_as(like)


def task_signal(denoiser, nets, x_t, t, a, images, labels):
    """What the denoiser learns about the task at one step, the same as during sampling (diffusion.sample): the
    gradient point, the gradient of the task loss at it on the batch images, and the batch loss. The point is x_t itself
    (--gradient-point noisy) or the clean estimate x0_hat made without the gradient (estimate; an extra pass without
    backpropagation)."""
    point = x_t
    if args.gradient_point == "estimate":
        with torch.no_grad():
            point = blind_estimate(bound(denoiser, a), x_t, t, table)
    grad, loss = diffusion_gradient(bench, shift, point, a, unflatten(theta, nets["base"].float()), x100[images], labels)
    return point, grad, loss


def fixed_set(zoo, seed):
    """A fixed set for the quick check: the first networks of the zoo, their own noise and gradient batch of images at
    every noise level, one fixed batch of EVAL_IMAGES images of every network's task for checking the network (not the
    batch of the gradient), and a batch of the same size of images of the same classes that the optimizer never sees."""
    generator = torch.Generator(device=device).manual_seed(seed)
    n = min(FIXED, zoo["size"])
    nets = {key: zoo[key][:n].to(device) for key in KEYS}
    images, labels = group_task_batch(nets["groups"], nets["k"], by_class, EVAL_IMAGES, generator)
    out = {"nets": nets, "images": images, "labels": labels, "levels": []}
    for level in LEVELS:
        eps = torch.randn(nets["z"].shape, device=device, generator=generator)
        t = torch.full((n,), level, device=device)
        batch_images, batch_labels = group_task_batch(nets["groups"], nets["k"], by_class, BATCH, generator)
        out["levels"].append({"level": level, "t": t, "batch_images": batch_images, "batch_labels": batch_labels}
                             | noised(nets, t, eps))
    out["unseen_images"], out["unseen_labels"] = group_task_batch(nets["groups"], nets["k"], unseen_by_class, EVAL_IMAGES, generator)
    return out


def network_quality(fixed, x, unseen=False):
    """Mean over networks of the loss (nats) and accuracy (%) of the networks of a fixed set at the point x."""
    losses, accuracy = network_quality_each(fixed, x, unseen=unseen)
    return losses.mean().item(), accuracy.mean().item()


@torch.no_grad()
def network_quality_each(fixed, x, chunk=64, unseen=False):
    """Loss and accuracy of every network of a fixed set at the point x on its fixed batch of images: images from the
    pool the gradient batches come from, or (unseen) images of the same classes that the optimizer never sees."""
    images, all_labels = (fixed["unseen_images"], fixed["unseen_labels"]) if unseen else (fixed["images"], fixed["labels"])
    losses, accuracy = [], []
    for i in range(0, len(x), chunk):
        a, base = fixed["nets"]["z_start"][i:i + chunk].float(), fixed["nets"]["base"][i:i + chunk].float()
        weights = network_weights(bench, latent_point(shift, a, x[i:i + chunk]), unflatten(theta, base))
        labels = all_labels[i:i + chunk]
        with torch.autocast("cuda", torch.bfloat16):
            logits = forward_many(network, weights, x100[images[i:i + chunk]]).float()
        losses.append(F.cross_entropy(logits.flatten(0, 1), labels.flatten(), reduction="none").view(len(labels), -1).mean(1))
        accuracy.append(100 * (logits.argmax(-1) == labels).float().mean(1))
    return torch.cat(losses), torch.cat(accuracy)


@torch.no_grad()
def denoising_check(denoiser, fixed, prefix):
    """At every noise level, with and without the gradient: the mean squared error of v and the quality of the network
    at the clean estimate x0_hat (diffusion.clean_estimate); for comparison, the network at the noisy point x_t and at
    the target x_0 itself."""
    out = {}
    out[f"{prefix}/network_loss_target"], out[f"{prefix}/accuracy_target"] = network_quality(fixed, fixed["levels"][0]["x0"])
    for lv in fixed["levels"]:
        tag = f"t{lv['level']:.2f}"
        out[f"{prefix}/network_loss_{tag}_noisy"], out[f"{prefix}/accuracy_{tag}_noisy"] = network_quality(fixed, lv["x_t"])
        parts = [slice(i, i + args.batch) for i in range(0, len(lv["t"]), args.batch)]  # memory as in a training step
        nets = [{key: value[part] for key, value in fixed["nets"].items()} for part in parts]
        signals = [task_signal(denoiser, n, lv["x_t"][part], lv["t"][part], lv["a"][part], lv["batch_images"][part],
                               lv["batch_labels"][part]) for n, part in zip(nets, parts)]
        for mode, on in (("grad", 1.0), ("blind", 0.0)):
            v = torch.cat([bound(denoiser, lv["a"][part])(lv["x_t"][part], lv["t"][part], grad, loss,
                                                           torch.full_like(lv["t"][part], on), point)
                           for n, part, (point, grad, loss) in zip(nets, parts, signals)])
            out[f"{prefix}/loss_{tag}_{mode}"] = F.mse_loss(v, lv["target"]).item()
            clean = clean_estimate(v, lv["x_t"], lv["t"], table)
            out[f"{prefix}/network_loss_{tag}_{mode}"], out[f"{prefix}/accuracy_{tag}_{mode}"] = network_quality(fixed, clean)
    return out


@torch.no_grad()
def sampling_check(denoiser, fixed, prefix):
    """The reverse process from pure noise on the first SAMPLED networks of a fixed set, on their own tasks, latent
    vectors a and base: the quality of the network at the end, with and without the gradient. On training networks this
    checks the mechanism itself (a seen network should be recovered), on held-out ones the transfer to a new task from
    the same distribution."""
    nets = {key: fixed["nets"][key][:SAMPLED] for key in KEYS}
    a, base = nets["z_start"].float(), unflatten(theta, nets["base"].float())
    generator = torch.Generator(device=device).manual_seed(3)

    def gradient_at(x):
        images, labels = group_task_batch(nets["groups"], nets["k"], by_class, BATCH, generator)
        return diffusion_gradient(bench, shift, x, a, base, x100[images], labels)

    out = {}
    for mode, guidance in (("grad", 1.0), ("blind", 0.0)):
        x = schedule(torch.ones(()), table)[1] * torch.randn(a.shape, device=device, generator=generator)  # sigma(1)
        x = sample(bound(denoiser, a), gradient_at, x, time_grid(SAMPLE_STEPS), guidance, gradient_point=args.gradient_point,
                   table=table)
        loss, accuracy = network_quality(fixed, x)
        out[f"{prefix}/sampled_{SAMPLE_STEPS}_steps_network_loss_{mode}"] = loss
        out[f"{prefix}/sampled_{SAMPLE_STEPS}_steps_accuracy_{mode}"] = accuracy
    return out


@torch.no_grad()
def loss_clock(zoo, levels=33, nets=512):
    """The clock "loss -> noise level" for states without noise: the mean batch loss of the noisy solutions of the zoo
    on a grid of levels t. It keeps the part from t = 0 up to the first level where the loss is not below the loss at
    the initialization w0 (at more noise a noisy solution is worse than the initialization); on that part the loss is
    made non-decreasing."""
    generator = torch.Generator(device=device).manual_seed(4)
    part = {key: zoo[key][:nets].to(device) for key in KEYS}
    a, x0 = part["z_start"].float(), noised(part, torch.zeros(nets, device=device), 0.0)["x0"]
    images, labels = group_task_batch(part["groups"], part["k"], by_class, BATCH, generator)

    def batch_loss(x):
        return torch.cat([task_loss(theta, network, latent_point(shift, a[i:i + args.batch], x[i:i + args.batch]),
                                    x100[images[i:i + args.batch]], labels[i:i + args.batch],
                                    unflatten(theta, part["base"][i:i + args.batch].float()))
                          for i in range(0, nets, args.batch)]).mean()

    start = batch_loss(anchor_point(x0))
    t = torch.linspace(0, 1, levels, device=device)
    eps = torch.randn(x0.shape, device=device, generator=generator)
    losses = torch.stack([batch_loss(alpha * x0 + sigma * eps) for alpha, sigma in zip(*schedule(t, table))])
    reached = (losses >= start).nonzero()
    last = reached[0].item() if len(reached) else levels - 1
    return {"t": t[:last + 1], "loss": losses[:last + 1].cummax(0).values}


@torch.no_grad()
def optimizer_check(denoiser, fixed, prefix):
    """The denoiser as an optimizer from the initialization w0 (diffusion.optimize) on the first SAMPLED networks of a
    fixed set, on their own tasks: the quality of the network after OPTIMIZER_STEPS steps. On held-out networks these
    are new tasks."""
    nets = {key: fixed["nets"][key][:SAMPLED] for key in KEYS}
    a, base = nets["z_start"].float(), unflatten(theta, nets["base"].float())
    generator = torch.Generator(device=device).manual_seed(3)
    out = {}

    def gradient_at(y):
        images, labels = group_task_batch(nets["groups"], nets["k"], by_class, BATCH, generator)
        return diffusion_gradient(bench, shift, y, a, base, x100[images], labels)

    def on_step(step, y):
        if step in OPTIMIZER_STEPS:
            loss, accuracy = network_quality(fixed, y)
            out[f"{prefix}/optimizer_{step}_steps_network_loss"] = loss
            out[f"{prefix}/optimizer_{step}_steps_accuracy"] = accuracy
            out[f"{prefix}/optimizer_{step}_steps_unseen_accuracy"] = network_quality(fixed, y, unseen=True)[1]

    optimize(bound(denoiser, a), gradient_at, anchor_point(a).clone(), max(OPTIMIZER_STEPS), check_clock, table, on_step, drift,
             args.state_average or None, floor, args.innovation, own_adam)
    return out


def quick_check(denoiser):
    """The quick check on the fixed sets of training and held-out networks: denoising_check and sampling_check
    (optimizer_check with --own-states and --path-states)."""
    numbers = {}
    if fixed["train"] is None:
        fixed["train"] = fixed_set(zoo, 1)
    if fixed["heldout"] is None and load_zoo(args.heldout, heldout):
        fixed["heldout"] = fixed_set(heldout, 2)
    for name in ("train", "heldout"):
        if fixed[name] is not None:
            prefix = name + "_networks"
            numbers.update(denoising_check(denoiser, fixed[name], prefix))
            check = optimizer_check if clock is not None else sampling_check
            numbers.update(check(denoiser, fixed[name], prefix))
    return numbers


def draw_networks(zoo, slot):
    """A random batch of zoo networks on the GPU. Rows are gathered from CPU memory into a pinned buffer and copied
    without waiting for the GPU; there are two buffers, and before being filled a buffer only waits for the end of its
    own previous copy (two steps earlier), so the CPU never stalls the GPU. With --path-states and --path-starts every
    network also gets state, one random point of its trajectory path[p], p from 1 to the second to last (drawn here, on
    the CPU; from p = 0, the initialization itself, the mean-squared target is the mean of all continuations, a network
    that does not work)."""
    buffer = buffers[slot]
    buffer["copied"].synchronize()
    idx = torch.randint(zoo["size"], (args.batch,), generator=cpu_generator)
    for key in KEYS:
        torch.index_select(zoo[key], 0, idx, out=buffer[key])
    if WITH_PATH:
        points = zoo["path"].shape[1]
        p = 1 + torch.randint(points - 2, (args.batch,), generator=cpu_generator)  # neither w0 nor the solution itself
        torch.index_select(zoo["path"].view(-1, *zoo["path"].shape[2:]), 0, idx * points + p, out=buffer["state"])
    nets = {key: buffer[key].to(device, non_blocking=True) for key in buffer if key != "copied"}
    buffer["copied"].record()
    return nets


# ---------------------------------------------------------------- zoo, model, optimizer, resumption

began = time.time()
zoo = {"files": [], "parts": []}
heldout = {"files": [], "parts": []}
fixed = {"train": None, "heldout": None}
while not load_zoo(args.zoo, zoo, STORED):
    print(f"waiting for files of training networks in {args.zoo}", flush=True)
    time.sleep(60)
note("zoo", f"{zoo['size']} networks in {len(zoo['files'])} files")

denoiser = Denoiser(**SIZES[args.size], memory=args.memory).to(device)
ema = copy.deepcopy(denoiser).requires_grad_(False)
optimizer = torch.optim.AdamW(denoiser.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=0.01, fused=True)
step, hours_before = 0, 0.0
next_final, next_compare = args.final_minutes / 60, args.first_compare_hours  # training hours of the next checks
checkpoint_path = folder / "checkpoint.pt"
if checkpoint_path.exists():
    state = torch.load(checkpoint_path, map_location=device)
    denoiser.load_state_dict(state["denoiser"])
    ema.load_state_dict(state["ema"])
    optimizer.load_state_dict(state["optimizer"])
    shift, table, clock = state["shift"], state.get("schedule"), state.get("clock_measured", state.get("clock"))
    step, hours_before = state["step"], state["hours"]
    next_final, next_compare = state["next_final"], state["next_compare"]
    note("resumed", f"step {step}, {hours_before:.2f} h of training")
else:
    shift = shift_statistics(zoo)  # computed once, then taken from the checkpoint
    table = None if args.schedule is None else {key: value.float().to(device)
                                                for key, value in torch.load(ROOT / args.schedule).items()
                                                if key in ("t", "alpha", "sigma")}
    if table is not None:  # x = 0 must be the initialization w0 (z = a), not the broken network at a + m
        shift["mean"] = torch.zeros_like(shift["mean"])
    clock = None
if (args.own_states or args.path_states) and clock is None:  # also when resuming a run that had no such states
    clock = loss_clock(zoo)
# The measured clock is kept in the checkpoint separately: power and floor can change on resuming.
clock_measured = clock
check_clock = None
if clock is not None:
    powered = lambda power: {"loss": clock_measured["loss"], "t": torch.maximum(
        clock_measured["t"][-1] * (clock_measured["t"] / clock_measured["t"][-1]) ** power, args.clock_floor * clock_measured["t"])}
    clock = powered(args.clock_power)
    check_clock = clock if args.check_clock_power is None else powered(args.check_clock_power)  # clock of the checks
    note("loss_clock", "loss -> noise level: " + ", ".join(f"{loss:.2f} -> {t:.3f}" for loss, t in
                                                           zip(clock["loss"].tolist(), clock["t"].tolist())))
if args.evidence is not None:  # level from the number of steps instead of the clock from the loss
    start = level_from_loss(torch.tensor([math.log(10)], device=device), clock_measured)
    clock = check_clock = {"k0": torch.tensor(args.evidence, device=device), "sigma": torch.sin(start * math.pi / 2)}
    note("step_clock", "chain step -> noise level: " + ", ".join(
        f"{k} -> {level_from_steps(torch.tensor(float(k), device=device), clock).item():.3f}" for k in (0, 10, 30, 100, 300, 1000, 3000)))
if table is not None:
    note("schedule", f"from a table: alpha(1) = {table['alpha'][-1]:.3f}, sigma(1) = {table['sigma'][-1]:.3f}, "
                     f"sigma(0) = {table['sigma'][0]:.3f}, {len(table['t'])} grid points")
note("shift_statistics", f"over {zoo['size']} networks: mean |m| {shift['mean'].abs().mean():.4f}, "
                         f"d: median {shift['scale'].median():.4f}, from {shift['scale'].min():.4f} to {shift['scale'].max():.4f}")
note("denoiser_parameters_millions", f"{sum(p.numel() for p in denoiser.parameters()) / 1e6:.1f}")
drift = ADAM_STEP / shift["scale"] if args.adam_step else None  # the step of the authors' Adam in units of x
floor = ADAM_STEP / shift["scale"] if args.step_floor else None  # the same, as the smallest chain step
own_adam = {"step": args.own_adam * ADAM_STEP / shift["scale"], "longer": True,  # Adam on top of model predictions
            "pinned": args.own_adam_pinned} if args.own_adam else None
model = torch.compile(denoiser)
evaluated = {**shift, "denoiser": torch.compile(ema),  # checks and comparisons use the moving average of the weights
             "gradient_point": args.gradient_point, "schedule": table, "clock": check_clock, "drift": drift,
             "average": args.state_average or None, "floor": floor, "innovation": args.innovation, "own_adam": own_adam}
params, ema_params = list(denoiser.parameters()), list(ema.parameters())


def save_checkpoint():
    state = {"denoiser": denoiser.state_dict(), "ema": ema.state_dict(), "optimizer": optimizer.state_dict(),
             "shift": shift, "schedule": table, "clock": clock, "clock_measured": clock_measured, "step": step,
             "hours": hours(), "next_final": next_final,
             "next_compare": next_compare,
             "size": args.size, "args": vars(args)}
    torch.save(state, checkpoint_path.with_suffix(".tmp"))
    checkpoint_path.with_suffix(".tmp").rename(checkpoint_path)


hours = lambda: hours_before + (time.time() - began) / 3600

# ---------------------------------------------------------------- training

generator = torch.Generator(device=device).manual_seed(1 + step)
cpu_generator = torch.Generator().manual_seed(1 + step)
buffers = [{key: torch.empty(args.batch, *zoo[key].shape[1:], dtype=zoo[key].dtype, pin_memory=True) for key in KEYS}
           | ({"state": torch.empty(args.batch, *zoo["path"].shape[2:], dtype=zoo["path"].dtype, pin_memory=True)}
              if WITH_PATH else {})
           | {"copied": torch.cuda.Event()} for _ in range(2)]
references = reference_curves(args.backbone)  # Adam on the weights and on the sphere, seeds 1001-1010
own = round(args.batch * args.own_states)  # this many own chains make a step at every training step
chain_sizes = (1, 2, 4, 8) if args.chain_classes is None else (args.chain_classes,)  # classes per label in chain tasks
draw_chain_tasks = lambda count: (draw_coarse_tasks(count, TRAIN_POOL, generator, device) if args.chain_coarse
                                  else draw_group_tasks(count, TRAIN_POOL, generator, device, chain_sizes))
on_path = round(args.batch * args.path_states)  # this many are states from the Adam trajectory (the last batch rows)
fresh = args.batch - own - on_path  # the rest (the first rows) are noisy solutions of the zoo
# Rows of own states (with --unroll > 1 they are not in the batch: only networks for new chains).
mine = slice(fresh, fresh + own)
inside = own if args.unroll == 1 else 0  # own states in the common batch


rms = lambda step: step.pow(2).mean((1, 2), keepdim=True).sqrt()  # step size of every network


def chain_estimate(chain, state, grad, batch_loss, direction, done):
    """The denoiser's estimate x0_hat at a state of an own chain: from the state, the gradient and batch loss at it,
    the Adam direction and the number of steps already taken, done."""
    x, level = state_input(state - drift * direction if args.adam_step else state, batch_loss, clock, table, done)
    with torch.autocast("cuda", torch.bfloat16):
        out = model(x, level, grad, batch_loss, chain["a"], place, torch.ones(len(state), device=device), state,
                    direction if args.memory else None).float()
    estimate = clean_estimate(out, x, level, table)
    # The estimate without the gradient is computed without a graph: the step's derivative goes through the other one.
    if args.innovation:
        with torch.no_grad():
            kept = x / schedule(level, table)[0][:, None, None] - blind_estimate(bound(model, chain["a"]), x, level, table)
        estimate = kept + estimate
    return estimate


def own_push(move, direction, done, seen):
    """An Adam step on top of the predictions (--own-adam) from the offset move = state - estimate and the moments of
    past predictions seen = (m, v): the step itself and the new moments. The second moment has no graph: it only
    normalizes the step."""
    m, v, n = 0.9 * seen[0] + 0.1 * move, seen[1], (done + 1)[:, None, None]
    if args.own_adam_pinned:  # step length as for the Adam step from the gradients; the model sets only the direction
        return own_adam["step"] * rms(direction) * m / rms(m).clamp_min(1e-12), (m, v)
    v = 0.999 * v + 0.001 * move.detach() ** 2
    return own_adam["step"] * (m / (1 - 0.9 ** n)) / ((v / (1 - 0.999 ** n)).sqrt() + 1e-12), (m, v)


def chain_step(chain, state, grad, batch_loss, direction, done, seen=None):
    """A step of own chains: the new state from the estimate chain_estimate (the same step formula as in the common
    batch and in diffusion.optimize). seen: the moments of the chain's past predictions (m, v) for --own-adam; returns
    the new state and the new moments (None without --own-adam)."""
    estimate = chain_estimate(chain, state, grad, batch_loss, direction, done)
    if args.own_adam:  # Adam on top of the predictions: Adam sets the step length, the model the direction
        push, seen = own_push(state - estimate, direction, done, seen)
        return torch.where(rms(state - estimate) >= rms(push), estimate, state - push), seen  # model step while longer
    return (state + not_shorter(estimate - state, floor * direction) if args.step_floor else estimate), None


def unrolled_chains(chain):
    """args.unroll steps in a row for the own chains chain (slices of pool; the moments are updated in place). Adds the
    gradient of the loss averaged over the unrolling steps to the gradients of the denoiser parameters, and returns the
    mean batch loss at the states before each step, the one at the last state, the last state itself and the
    accumulated sum of states.

    The network after every step is judged: its loss on a fresh batch; the derivative of the loss with respect to the
    network is the batch gradient itself, so the graph of the Theta decoder is not needed. Without --judge-readout the
    state itself is judged (the judge is the batch whose gradient will be the input of the next step); with it, the
    average of the chain's states with coefficient --state-average (running_mean, as in diffusion.optimize), on a
    separate batch. The gradient and the loss enter a step detached from the state (as for an ordinary optimizer).

    Memory does not grow with the length of the unrolling: the steps are first made without a graph (the states and the
    inputs of the steps are kept), then the backward pass goes from the last step to the first and the graph of each
    step is rebuilt. back is the derivative of the summed loss with respect to the state after a step: what came back
    through the following steps plus its contribution to the judged averages (back_total is the derivative with respect
    to the accumulated sum of states; with coefficient 0 the sum is the state itself)."""
    base, weight = unflatten(theta, chain["base"]), 1 / (own * args.unroll)
    average = args.state_average if args.judge_readout else 0.0

    def gradient(point, images_by_class=by_class):
        images, labels = group_task_batch(chain["groups"], chain["k"], images_by_class, BATCH, generator)
        return diffusion_gradient(bench, shift, point, chain["a"], base, x100[images], labels)

    state, total, steps, seen = chain["y"], chain["total"], [], (chain["pm"].clone(), chain["pv"].clone())
    window_mean = torch.zeros_like(state)
    with torch.no_grad():
        grad, batch_loss = gradient(state)
        for _ in range(args.unroll):
            # The chain's step counter grew: it is the number of states including the new one.
            direction = adam_direction(grad, chain)
            before = seen
            new, seen = chain_step(chain, state, grad, batch_loss, direction, chain["count"] - 1, seen)
            total, mean = running_mean(total, new, chain["count"], average)
            new_grad, new_loss = gradient(new)  # input of the next step
            # Judge: the loss gradient at the judged point; by default at the new state, on the batch of the next step.
            judge = new_grad
            if args.judge_readout or args.judge_unseen:
                judge = gradient(mean if args.judge_readout else new, unseen_by_class if args.judge_unseen else by_class)[0]
            steps.append((state, grad, batch_loss, direction, judge, chain["count"].clone(), before))
            state, grad, batch_loss = new, new_grad, new_loss
            window_mean += new / args.unroll
        if args.own_adam:
            chain["pm"].copy_(seen[0]), chain["pv"].copy_(seen[1])
        beyond = 0.0
        if args.beyond:  # derivative of the loss beyond the window with respect to the last state: the gradient at the
            # mean state of the window (the noise of its steps is averaged out, the slope along flat directions remains)
            # times the number of steps
            beyond = args.beyond * weight * torch.stack([gradient(window_mean)[0] for _ in range(4)]).mean(0)
    # back_m: derivative with respect to the first moment of the predictions after a step (--own-adam).
    back, back_total, back_m = beyond, 0.0, 0.0
    for start, grad, loss_before, direction, judge, count, seen in reversed(steps):
        lever = (1 + (count - 1) / clock["k0"]).sqrt()[:, None, None] if args.lever_weight else 1.0
        back_total = lever * weight * judge / (1 - average ** count)[:, None, None] + average * back_total
        back = back + (1 - average) * back_total
        start = start.detach().requires_grad_()
        # A step's prediction stays in the first moment of the next steps: the moment goes back together with the state.
        if args.own_adam:
            seen = (seen[0].detach().requires_grad_(), seen[1])
        new, new_seen = chain_step(chain, start, grad, loss_before, direction, count - 1, seen)
        ((back * new).sum() + ((back_m * new_seen[0]).sum() if args.own_adam else 0.0)).backward()
        back = start.grad
        if args.own_adam:
            back_m = seen[0].grad
    return torch.stack([step[2].mean() for step in steps]).mean(), batch_loss.mean(), state, total


def waypoint_chains(chain):
    """The target "a point further along the trajectory" instead of unrolling (--waypoint D). The idea is from Lt-Di
    (https://arxiv.org/abs/2502.01117): learn a step from intermediate points of a real training trajectory rather than
    from the destination; the long horizon is built into the target, and there is no backward pass through the steps.
    The chains chain make args.unroll steps as the student, without a graph, so the training states are the student's
    own. At four states along the way the teacher, Adam with step TEACHER_STEP and the chain's moments, makes D steps on
    fresh batches; the target is the mean of its states over the second half of the way. Adds to the parameter
    gradients the gradient of the relative error: the squared distance from the student's estimate x0_hat (its step
    from the same state) to the target, as a share of the squared distance from the state to the target (1: the student
    stands still, 0: it stepped onto the target). Returns the mean batch loss at the states, the relative error, the
    distance from the state to the target (root mean square over the numbers of a state), the last state and the
    accumulated sum of states."""
    def gradient(point, groups, k, a, base):
        images, labels = group_task_batch(groups, k, by_class, BATCH, generator)
        return diffusion_gradient(bench, shift, point, a, base, x100[images], labels)

    own_task = (chain["groups"], chain["k"], chain["a"], unflatten(theta, chain["base"]))
    state, total, marks, losses, every = chain["y"], chain["total"], [], [], args.unroll // 4
    with torch.no_grad():
        for i in range(args.unroll):
            grad, batch_loss = gradient(state, *own_task)
            direction = adam_direction(grad, chain)
            # A state where the step learns: the step's input and the chain's moments for the teacher.
            if i % every == every - 1:
                marks.append((state, grad, batch_loss, direction, chain["count"] - 1, chain["m"].clone(), chain["v"].clone()))
            state = chain_step(chain, state, grad, batch_loss, direction, chain["count"] - 1)[0]
            total, _ = running_mean(total, state, chain["count"], args.state_average)
            losses.append(batch_loss.mean())
        start, grad, batch_loss, direction, done, m, v = (torch.cat(column) for column in zip(*marks))
        repeat = lambda value: value.repeat(len(marks), *[1] * (value.dim() - 1))
        task = (repeat(chain["groups"]), repeat(chain["k"]), repeat(chain["a"]), unflatten(theta, repeat(chain["base"])))
        teacher, unit = {"m": m, "v": v, "count": done + 1}, TEACHER_STEP / shift["scale"]
        point, target = start - unit * direction, 0.0  # teacher's first step: the gradient the student sees
        for i in range(1, args.waypoint):
            point = point - unit * adam_direction(gradient(point, *task)[0], teacher)
            if i >= args.waypoint // 2:
                target = target + point / (args.waypoint - args.waypoint // 2)
    estimate = chain_step({"a": task[2]}, start, grad, batch_loss, direction, done)[0]
    distance = (start - target).pow(2).mean((1, 2))
    error = ((estimate - target).pow(2).mean((1, 2)) / distance).mean()
    error.backward()
    return torch.stack(losses).mean(), error.detach(), distance.sqrt().mean(), state, total


def clean_gradient_chains(chain):
    """The target "gradient of a large batch" instead of unrolling (--clean-gradient N, together with --own-adam). The
    chains chain make args.unroll steps without a graph (the step is Adam on top of the predictions, chain_step). At
    four states along the way the gradient at the same point is computed over N batches. Adds to the parameter gradients
    the gradient of the loss 1 - cosine between the predicted offset y - x0_hat and this gradient, only where the step
    is made by Adam on top of the predictions (the model's own step is shorter): the target leaves alone the fast start,
    where the model's step is not the gradient direction. Returns the mean batch loss at the states; the cosines with
    the large-batch gradient of the prediction, of the one-batch gradient and of the direction of the Adam step from the
    gradients (a memory of about ten batches: the prediction has to beat it, otherwise it is no better than Adam); the
    last state and the accumulated sum of states."""
    def gradient(point, groups, k, a, base):
        images, labels = group_task_batch(groups, k, by_class, BATCH, generator)
        return diffusion_gradient(bench, shift, point, a, base, x100[images], labels)

    own_task = (chain["groups"], chain["k"], chain["a"], unflatten(theta, chain["base"]))
    state, total, marks, losses, every = chain["y"], chain["total"], [], [], args.unroll // 4
    seen = (chain["pm"].clone(), chain["pv"].clone())
    with torch.no_grad():
        for i in range(args.unroll):
            grad, batch_loss = gradient(state, *own_task)
            direction = adam_direction(grad, chain)
            # A state where the prediction learns: the step's input and the prediction moments before it.
            if i % every == every - 1:
                marks.append((state, grad, batch_loss, direction, chain["count"] - 1, *seen))
            state, seen = chain_step(chain, state, grad, batch_loss, direction, chain["count"] - 1, seen)
            total, _ = running_mean(total, state, chain["count"], args.state_average)
            losses.append(batch_loss.mean())
        chain["pm"].copy_(seen[0]), chain["pv"].copy_(seen[1])
        start, grad, batch_loss, direction, done, pm, pv = (torch.cat(column) for column in zip(*marks))
        repeat = lambda value: value.repeat(len(marks), *[1] * (value.dim() - 1))
        task = (repeat(chain["groups"]), repeat(chain["k"]), repeat(chain["a"]), unflatten(theta, repeat(chain["base"])))
        target = torch.stack([gradient(start, *task)[0] for _ in range(args.clean_gradient)]).mean(0)
    move = start - chain_estimate({"a": task[2]}, start, grad, batch_loss, direction, done)
    with torch.no_grad():
        active = (rms(move) < rms(own_push(move, direction, done, (pm, pv))[0])).flatten().float()
    cosine = lambda vector: F.cosine_similarity(vector.flatten(1), target.flatten(1), dim=1)
    among_active = lambda value: (active * value).sum() / active.sum().clamp_min(1)
    predicted = among_active(cosine(move))
    (1 - predicted).backward()
    return torch.stack(losses).mean(), predicted.detach(), among_active(cosine(grad)), among_active(cosine(direction)), state, total


def chain_lengths(count):
    low, high = CHAIN_STEPS_LEAST, args.chain_steps
    return (low * (high / low) ** torch.rand(count, device=device, generator=generator)).long()


if own:  # own chains: a zoo network (a, base), a random task, the state y (starting at the initialization), steps left
    idx = torch.randint(zoo["size"], (own * POOL_ROUNDS,), generator=cpu_generator)
    pool = {"a": zoo["z_start"][idx].to(device).float(), "base": zoo["base"][idx].to(device).float(),
            "left": chain_lengths(len(idx))}
    pool["groups"], pool["k"] = draw_chain_tasks(len(idx))
    pool["y"] = anchor_point(pool["a"]).clone()
    pool.update(no_moments(pool["y"]))  # the chain's memory of past gradients: m, v, count
    pool["total"] = torch.zeros_like(pool["y"])  # accumulated sum of the chain's states (for --judge-readout)
    pool["pm"], pool["pv"] = torch.zeros_like(pool["y"]), torch.zeros_like(pool["y"])  # prediction moments, --own-adam
cache = {}  # Adam runs on the held-out tasks for the full comparison: independent of the model, computed once
loss_sum, norm_sum, noisy_sum, function_sum, function_count = 0.0, 0.0, 0.0, 0.0, 0
# Over own states: batch loss at the state, at the estimate x0_hat, noise level
# (with --waypoint and --clean-gradient the second to fourth numbers are different, see the note this program writes into runs/<run>/journal.txt).
own_sums = torch.zeros(4, device=device)
# Over trajectory states: batch loss at the state, at the estimate x0_hat, squared error.
path_sums = torch.zeros(3, device=device)
interval_began, interval_step = time.time(), step
last_checkpoint = time.time()
events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
first_step = step + 1
torch.cuda.empty_cache()  # the preparation (loss table, fixed sets of the checks) took memory once
try:
    while hours() < args.hours and (args.max_step == 0 or step < args.max_step):
        step += 1
        # Also at the first step of a run: the timing is needed before the first journal line.
        timed = step % 100 == 50 or step == first_step
        drawn = draw_networks(zoo, step % 2)
        nets = {key: value[:fresh] for key, value in drawn.items()}  # the rest: networks for new own chains
        t = torch.rand(fresh, device=device, generator=generator) ** args.t_power
        eps = torch.randn(nets["z"].shape, device=device, generator=generator)
        if timed:
            events[0].record()
        inputs = noised(nets, t, eps)
        images, labels = group_task_batch(nets["groups"], nets["k"], by_class, BATCH, generator)
        if args.gradient_off < 1:
            point, grad, point_loss = task_signal(model, nets, inputs["x_t"], t, inputs["a"], images, labels)
        else:  # no example gets the gradient as input: do not compute it
            point, grad, point_loss = inputs["x_t"], torch.zeros_like(inputs["x_t"]), torch.ones(fresh, device=device)
        use = (torch.rand(fresh, device=device, generator=generator) >= args.gradient_off).float()
        x_in, a_in, groups, k, base = inputs["x_t"], inputs["a"], nets["groups"], nets["k"], nets["base"].float()
        momentum = torch.zeros(fresh + inside + on_path, *x_in.shape[1:], device=device) if args.memory else None
        if own:
            rows = slice(own * (step % POOL_ROUNDS), own * (step % POOL_ROUNDS + 1))
            chain = {key: value[rows] for key, value in pool.items()}
        if inside:  # states of own chains: gradient and loss at the network y itself, noise level from the loss
            images, labels = group_task_batch(chain["groups"], chain["k"], by_class, BATCH, generator)
            own_grad, own_loss = diffusion_gradient(bench, shift, chain["y"], chain["a"], unflatten(theta, chain["base"]),
                                                    x100[images], labels)
            direction = adam_direction(own_grad, chain)  # chain slices are views of pool: moments update in place
            own_x, own_t = state_input(chain["y"] - drift * direction if args.adam_step else chain["y"], own_loss, clock, table,
                                           chain["count"] - 1)
            if args.memory:
                momentum[mine] = direction
            x_in, t, grad, point_loss, a_in, use, point, groups, k, base = (torch.cat(pair) for pair in (
                (x_in, own_x), (t, own_t), (grad, own_grad), (point_loss, own_loss), (a_in, chain["a"]),
                (use, torch.ones_like(own_t)), (point, chain["y"]), (groups, chain["groups"]), (k, chain["k"]),
                (base, chain["base"])))
        if on_path:  # states from the Adam trajectory: like own states, but with a known solution of the same network
            route = {key: value[fresh + own:] for key, value in drawn.items()}
            route_a = route["z_start"].float()
            route_y = (route["state"].float() - route_a - shift["mean"]) / shift["scale"]
            route_x0 = (route["z"].float() - route_a - shift["mean"]) / shift["scale"]
            images, labels = group_task_batch(route["groups"], route["k"], by_class, BATCH, generator)
            route_grad, route_loss = diffusion_gradient(bench, shift, route_y, route_a, unflatten(theta, route["base"].float()),
                                                        x100[images], labels)
            route_x, route_t = state_input(route_y, route_loss, clock, table)
            x_in, t, grad, point_loss, a_in, use, point, groups, k, base = (torch.cat(pair) for pair in (
                (x_in, route_x), (t, route_t), (grad, route_grad), (point_loss, route_loss), (a_in, route_a),
                (use, torch.ones_like(route_t)), (point, route_y), (groups, route["groups"]), (k, route["k"]),
                (base, route["base"].float())))
        if timed:
            events[1].record()
        with torch.autocast("cuda", torch.bfloat16):
            v = model(x_in, t, grad, point_loss, a_in, place, use, point, momentum).float()
        mse = F.mse_loss(v[:fresh], inputs["target"])
        loss = mse
        # With lambda = 0 and no states: only for the journal.
        if args.function_weight > 0 or inside or on_path or step % 100 == 0:
            with torch.set_grad_enabled(args.function_weight > 0 or inside > 0 or on_path > 0):
                clean = judged = clean_estimate(v, x_in, t, table)  # the estimate x0_hat in float32
                # The own chain step is not shorter than the Adam step; the point after the step is judged.
                if inside and args.step_floor:
                    stepped = chain["y"] + not_shorter(clean[mine] - chain["y"], floor * direction)
                    judged = torch.cat([clean[:fresh], stepped, clean[fresh + inside:]])
                images, labels = group_task_batch(groups, k, by_class, BATCH, generator)
                if inside and args.judge_unseen:  # an own state is judged on images that the optimizer does not see
                    images[mine], labels[mine] = group_task_batch(chain["groups"], chain["k"], unseen_by_class, BATCH, generator)
                function = task_loss(theta, network, latent_point(shift, a_in, judged), x100[images], labels,
                                     unflatten(theta, base))
            if args.function_weight > 0:
                weight = inputs["alpha"].flatten() ** 2 if table is None else 1.0
                loss = loss + args.function_weight * (weight * function[:fresh]).mean()
            if inside:  # an own state has no target: its loss is the quality of the network at the estimate
                loss = loss + function[mine].mean()
                own_sums[:3] += torch.stack([own_loss.mean(), function[mine].detach().mean(), own_t.mean()])
                stepped_to = judged[mine].detach()
            if on_path:  # a trajectory state has a target: the final solution of the same network
                path_mse = F.mse_loss(clean[fresh + inside:], route_x0)
                loss = loss + path_mse + function[fresh + inside:].mean()
                path_sums += torch.stack([route_loss.mean(), function[fresh + inside:].detach().mean(), path_mse.detach()])
            function_sum, function_count = function_sum + function[:fresh].detach().mean(), function_count + 1
        noisy_sum += point_loss[:fresh].mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if own and args.unroll > 1:  # the gradient of the unrolling is added to the gradient of the common batch
            if timed:  # once in a hundred steps: gradient norm of the common batch alone, to see the unrolling's share
                main_norm = torch.stack([p.grad.norm() for p in params if p.grad is not None]).norm()
            extra = torch.zeros((), device=device)
            if args.waypoint:  # the third number is the distance from the state to the target
                before, after, far, stepped_to, summed = waypoint_chains(chain)
            elif args.clean_gradient:  # cosines with large-batch gradient: prediction, batch gradient, Adam direction
                before, after, far, extra, stepped_to, summed = clean_gradient_chains(chain)
            else:  # the noise level does not accumulate in the unrolling
                (before, after, stepped_to, summed), far = unrolled_chains(chain), torch.zeros((), device=device)
            own_sums += torch.stack([before, after, far, extra])
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        for group in optimizer.param_groups:
            group["lr"] = args.lr * min(1.0, step / args.warmup)
        optimizer.step()
        decay = min(0.9999, (1 + step) / (10 + step))  # warmup of the moving average
        # An update with unrolling carries own * K chain steps instead of 128 for an ordinary one: the memory of the
        # average is as many times shorter, otherwise the checked weights lag behind by hours.
        if args.unroll > 1:
            decay = decay ** (own * args.unroll / 128)
        torch._foreach_lerp_(ema_params, params, 1 - decay)
        if own:  # chain step: the new state is the estimate x0_hat; finished chains restart with a new network and task
            pool["left"][rows] -= args.unroll
            done = pool["left"][rows] <= 0
            new_groups, new_k = draw_chain_tasks(own)
            new_a, new_y = drawn["z_start"][mine].float(), anchor_point(chain["y"])
            if args.path_starts > 0:  # some new chains start from a trajectory point of a zoo network, on its own task
                on_route = torch.rand(own, device=device, generator=generator) < args.path_starts
                new_y = torch.where(on_route[:, None, None], (drawn["state"][mine].float() - new_a - shift["mean"]) / shift["scale"], new_y)
                new_groups = torch.where(on_route[:, None, None], drawn["groups"][mine].to(new_groups.dtype), new_groups)
                new_k = torch.where(on_route, drawn["k"][mine].to(new_k.dtype), new_k)
            for key, value in (("y", torch.where(done[:, None, None], new_y, stepped_to)),
                               ("a", torch.where(done[:, None, None], new_a, chain["a"])),
                               ("base", torch.where(done[:, None], drawn["base"][mine].float(), chain["base"])),
                               ("groups", torch.where(done[:, None, None], new_groups, chain["groups"])),
                               ("k", torch.where(done, new_k, chain["k"])),
                               ("m", torch.where(done[:, None, None], 0.0, chain["m"])),
                               ("v", torch.where(done[:, None, None], 0.0, chain["v"])),
                               ("pm", torch.where(done[:, None, None], 0.0, chain["pm"])),
                               ("pv", torch.where(done[:, None, None], 0.0, chain["pv"])),
                               ("count", torch.where(done, 0.0, chain["count"])),
                               ("total", torch.where(done[:, None, None], 0.0, summed if args.unroll > 1 else chain["total"])),
                               ("left", torch.where(done, chain_lengths(own), pool["left"][rows]))):
                pool[key][rows] = value
        if timed:
            events[2].record()
        loss_sum += mse.detach()
        norm_sum += norm

        if step % 100 == 0:
            count = step - interval_step
            metrics(step, **{
                "train/loss": loss_sum.item() / count, "train/gradient_norm": norm_sum.item() / count,
                "train/loss_at_gradient_point": noisy_sum.item() / count, "train/function_loss": function_sum.item() / function_count,
                **({"train/own_state_loss": own_sums[0].item() / count, "train/own_estimate_loss": own_sums[1].item() / count,
                    "train/own_noise_level": own_sums[2].item() / count} if own and not args.waypoint and not args.clean_gradient else {}),
                **({"train/own_state_loss": own_sums[0].item() / count, "train/predicted_cosine": own_sums[1].item() / count,
                    "train/batch_cosine": own_sums[2].item() / count, "train/adam_cosine": own_sums[3].item() / count}
                   if args.clean_gradient else {}),
                **({"train/own_state_loss": own_sums[0].item() / count, "train/waypoint_error": own_sums[1].item() / count,
                    "train/waypoint_distance": own_sums[2].item() / count} if args.waypoint else {}),
                **({"train/main_batch_gradient_norm": main_norm.item()} if own and args.unroll > 1 else {}),
                **({"train/path_state_loss": path_sums[0].item() / count, "train/path_estimate_loss": path_sums[1].item() / count,
                    "train/path_mse": path_sums[2].item() / count} if on_path else {}),
                "train/learning_rate": args.lr * min(1.0, step / args.warmup),
                "train/steps_per_second": count / (time.time() - interval_began),
                "time/task_gradient_ms": events[0].elapsed_time(events[1]),
                "time/denoiser_step_ms": events[1].elapsed_time(events[2]),
                "time/hours": hours(), "zoo/networks": zoo["size"],
                "memory/peak_gb": torch.cuda.max_memory_allocated() / 2**30})
            loss_sum, norm_sum, noisy_sum, function_sum, function_count = 0.0, 0.0, 0.0, 0.0, 0
            own_sums.zero_()
            path_sums.zero_()
            interval_began, interval_step = time.time(), step
            if time.time() - last_checkpoint > 60 * CHECKPOINT_MINUTES:  # only on multiples of 100: the timing of a
                save_checkpoint()                                           # step (step 50 of each hundred) is there
                last_checkpoint = time.time()

        if step % args.reload_every == 0 and load_zoo(args.zoo, zoo, STORED):
            note("zoo", f"step {step}: {zoo['size']} networks in {len(zoo['files'])} files")

        if step % args.check_every == 0:
            checked = time.time()
            numbers = quick_check(evaluated["denoiser"])
            metrics(step, **numbers, **{"check/seconds": time.time() - checked})
            interval_began += time.time() - checked
            torch.cuda.empty_cache()  # a check takes twice the memory of training; do not hold it between checks

        if hours() >= next_final:
            checked = time.time()
            numbers = final_numbers(bench, evaluated, references)
            metrics(step, **numbers, **{"final/seconds": time.time() - checked})
            next_final = hours() + args.final_minutes / 60  # from the end of the check: no back-to-back checks
            interval_began += time.time() - checked
            torch.cuda.empty_cache()

        if hours() >= next_compare:
            checked = time.time()
            numbers = compare(bench, evaluated, folder / "figures" / f"compare_{step:07d}.png", cache=cache)
            torch.save({"ema": ema.state_dict(), "shift": shift, "schedule": table, "step": step, "hours": hours(), "size": args.size,
                        "gradient_point": args.gradient_point},
                       folder / f"ema_{step:07d}.pt")  # for the curve "quality during training"
            metrics(step, **numbers, **{"compare/seconds": time.time() - checked})
            next_compare = hours() + args.compare_hours
            interval_began += time.time() - checked
    save_checkpoint()
    note("Status", f"finished: step {step}, {hours():.2f} h")
except BaseException as error:
    note("Status", f"failed: step {step}, {type(error).__name__}: {error}")
    raise

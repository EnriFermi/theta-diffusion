"""Optimization through the denoiser: the method of the post, and the controls of its figure "Take it apart".

Theta's latent optimization is Adam on the latent vectors z, with the weights of the network base + decode(shell(z)).
Here a diffusion denoiser, trained on the solutions of the zoo, sits between the optimizer's variable and the decoder:

    the variable y starts at the initialization itself (z = a, i.e. y = -m / d);
    the network on which the loss and the accuracy are computed is x̂_0 = D(alpha(t) y, t): the denoiser's estimate of
    the clean solution, reading y as a point at noise level t; the task-gradient input of the denoiser is switched off,
    and the level t is fixed;
    the gradient of the mini-batch loss reaches y through the denoiser (J^T g), and the step is taken on y.

The step on y (--rule):
    adam    an Adam step, as in Theta's latent optimization (moments 0.9 and 0.999);
    chunks  no Adam: a running mean of the gradients (coefficient --momentum, 0.9), each of the 126 chunks of the mean
            divided by its own root mean square; a step of fixed length --lr along it; no second moments.
--lr is in the units of Theta's latent vectors; the step on y is --lr / d.

One step is one mini-batch gradient, as in Theta's latent optimization. Accuracy is measured on the network decoded
from a running mean of the estimates x̂_0 (--average, corrected for the start). Back-propagating the loss at the
denoiser's estimate through the denoiser is the trick of diffusion posterior sampling (Chung et al., "Diffusion
Posterior Sampling for General Noisy Inverse Problems", https://arxiv.org/abs/2209.14687). Nothing is trained here: the
denoiser is a checkpoint runs/<run>/checkpoint.pt written by train.py or train_node.py.

Controls (--variant; the figure "Take it apart" of the post):
    full      the method as described above;
    straight  the loss is evaluated at the denoiser's estimate, but the step uses the raw gradient there instead of
              back-propagating through the denoiser (no Jacobian);
    frozen    back-propagate through the denoiser's Jacobian taken once, at the starting point;
    start     only the starting point: start from the denoiser's first estimate, then plain steps without the denoiser.
--permute: CIFAR-10 with its labels permuted: label c becomes (c - 3) mod 10, in the mini-batches and in the accuracy.
--batch-times K (diagnostic, full variant only): the gradient of a step is the mean over K mini-batches, so a step costs
K gradients.
--decay: the step on y decays to zero by a cosine over --steps steps. --other: another image dataset instead of
CIFAR-10 (mnist, fashion_mnist, kmnist, eurosat; prepared by src/prepare_other_images.py).
--off-at K (the check "denoiser taken out"): the first K steps are the method unchanged; after step K the variable
becomes the denoiser's estimate x̂_0 of step K, and plain Adam on the latent vectors goes on from there: step
--off-lr, empty Adam memory, no denoiser; accuracy is read at the same running mean of the points. --off-warmup W: after the hand-over the step grows linearly from zero over W steps (an
Adam with empty memory at an already trained point otherwise knocks the network down with its first steps).
--off-shell: after the hand-over the latent point is put back on the sphere after every step up to step 1,500, so the
continuation is Theta's latent optimization itself (the network does not change at the hand-over). K = 0: the
denoiser is applied once, to the starting point ("first guess only"; without --off-shell and warm-up this is
--variant start with the step --off-lr; at --level 0 the estimate is the starting point itself, and with --off-shell
--average 0.98 --off-lr 0.05 the run repeats the tuned baseline). Answers whether the denoiser keeps working after
the first steps or only gives a head start.

Examples (the settings of the post: noise level 0.4, Adam step 0.075, fixed step length 0.018):
    python src/through_denoiser.py --run node_26295 --lr 0.075 --seeds 4001 4050 --steps 4000 --tag final
    python src/through_denoiser.py --run node_26295 --rule chunks --lr 0.018 --seeds 4001 4050 --steps 4000 --tag final
    python src/through_denoiser.py --run node_26295 --lr 0.075 --heldout --seeds 6001 6032 --steps 4000 --tag final
    python src/through_denoiser.py --run node_26295 --lr 0.075 --variant straight
    python src/through_denoiser.py --run node_26295 --lr 0.075 --off-at 100 --off-lr 0.075 --off-warmup 100 --seeds 4001 4050 --tag final
    python src/through_denoiser.py --run node_26295 --lr 0.075 --off-at 800 --off-lr 0.008 --off-shell --average 0.98 --seeds 4001 4050 --tag final
Output: a summary line, results/through_denoiser_<run>_level<t>_<rule><lr>....json and the accuracy curves of every
run next to it, ..._curves.pt
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch

from benchmark import (EVAL_EVERY, SHELL_STEPS, anchors, cifar10_task, diffusion_gradient, first_crossing, group_tasks, initial_weights,
                       latent_point, load_benchmark, load_svhn, median, network_weights)
from diffusion import Denoiser, adam_direction, clean_estimate, no_moments, running_mean, schedule
from latent import shell

ROOT = Path(__file__).resolve().parents[1]
SIZES = {30: dict(width=512, depth=10, heads=8), 85: dict(width=768, depth=12, heads=12),
         300: dict(width=1024, depth=24, heads=16)}  # as in train.py

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--run", required=True, help="folder runs/<name> with checkpoint.pt")
parser.add_argument("--level", type=float, default=0.4, help="noise level t at which the denoiser reads y")
parser.add_argument("--rule", default="adam", choices=["adam", "chunks"], help="step rule on y (see above)")
parser.add_argument("--lr", type=float, default=None,
                    help="step on y in the units of the latent vectors (default 0.05 for adam, 0.0125 for chunks)")
parser.add_argument("--momentum", type=float, default=0.9,
                    help="coefficient of the running mean of the gradients: Adam's first moment and the mean of chunks")
parser.add_argument("--average", type=float, default=0.99, help="coefficient of the running mean of the estimates x̂_0")
parser.add_argument("--steps", type=int, default=3000)
parser.add_argument("--decay", action="store_true",
                    help="the step on y decays to zero by a cosine over --steps steps (comparison at the end of a full run)")
parser.add_argument("--seeds", type=int, nargs=2, default=[3001, 3016], help="first and last seed")
parser.add_argument("--heldout", action="store_true", help="tasks from the held-out CIFAR-100 classes instead of CIFAR-10")
parser.add_argument("--svhn", action="store_true", help="SVHN instead of CIFAR-10 (benchmark.load_svhn)")
parser.add_argument("--other", default=None,
                    help="another image dataset instead of CIFAR-10: mnist, fashion_mnist, kmnist, eurosat "
                         "(src/prepare_other_images.py)")
parser.add_argument("--marks", type=int, nargs="*", default=[100, 300, 1000, 2000, 3000],
                    help="steps at which the accuracy is printed; multiples of 10")
parser.add_argument("--tag", default="", help="suffix of the result file names")
parser.add_argument("--batch-times", type=int, default=1,
                    help="diagnostic: the gradient of a step is the mean over this many mini-batches (a step costs as many "
                         "mini-batch gradients)")
parser.add_argument("--off-at", type=int, default=None,
                    help="check \"denoiser taken out\": after this step the variable becomes the last estimate x̂_0, and "
                         "plain Adam on the latent vectors goes on with step --off-lr and empty memory")
parser.add_argument("--off-lr", type=float, default=0.05,
                    help="Adam step after --off-at (0.05 is the step of the tuned baseline)")
parser.add_argument("--off-warmup", type=int, default=0,
                    help="after --off-at the step grows linearly from zero over this many steps")
parser.add_argument("--off-shell", action="store_true",
                    help=f"after --off-at the latent point is put back on the sphere after every step up to step "
                         f"{SHELL_STEPS}, as in Theta's latent optimization")
parser.add_argument("--variant", default="full", choices=["full", "straight", "frozen", "start"],
                    help="control of the figure \"Take it apart\" (see above)")
parser.add_argument("--permute", action="store_true", help="CIFAR-10 with permuted labels (label numbers rolled by 3)")
args = parser.parse_args()
args.lr = args.lr or {"adam": 0.05, "chunks": 0.0125}[args.rule]

bench = load_benchmark("theta-200M", "cuda")
outside = "svhn" if args.svhn else args.other  # a task from another image dataset instead of CIFAR-10
if outside:
    load_svhn(bench, outside)
state = torch.load(ROOT / "runs" / args.run / "checkpoint.pt", map_location="cuda")
shift, table = state["shift"], state.get("schedule")
denoiser = Denoiser(**SIZES[state["size"]], memory=state["args"].get("memory", False)).cuda().eval().requires_grad_(False)
denoiser.load_state_dict(state["ema"])

seeds = list(range(args.seeds[0], args.seeds[1] + 1))
if args.heldout:  # these tasks have no held-out training images: both columns of steps use the test images of the task
    task = group_tasks(bench, len(seeds), seeds[0])
    task["accuracy"]["val"] = task["accuracy"]["test"]
else:
    task = cifar10_task(bench, seeds, permutation=torch.arange(10).roll(3) if args.permute else None,
                        data=outside or "cifar10")
a, base = anchors(bench, initial_weights(seeds, "cuda"))
y = (-shift["mean"] / shift["scale"]).expand(len(seeds), *a.shape[1:]).clone()  # z = a: the network at y is w0 itself
ones, moments, total = torch.ones(len(seeds), device="cuda"), no_moments(y), torch.zeros_like(y)
mean_grad = torch.zeros_like(y)
t = args.level * ones
alpha = schedule(t, table)[0][:, None, None]
step_size = args.lr / shift["scale"]  # the step in the units of the diffusion variable


def estimate_at(point):
    """The denoiser's estimate x̂_0 = D(alpha(t) point, t), with its gradient input switched off."""
    x = alpha * point
    with torch.autocast("cuda", torch.bfloat16):
        out = denoiser(x, t, torch.zeros_like(x), ones, a, bench["place"], 0 * ones, torch.zeros_like(x)).float()
    return clean_estimate(out, x, t, table)


def on_shell(point):
    """The same network (its weights are read at shell(z)), with the latent point z = a + m + d point put on the sphere."""
    return (shell(latent_point(shift, a, point)) - a - shift["mean"]) / shift["scale"]


def hand_over(point):
    """Denoiser taken out: the variable becomes the latent point of the network `point`; Adam's memory starts anew."""
    return (on_shell(point) if args.off_shell else point).detach().clone(), no_moments(point), args.off_lr / shift["scale"]


y0 = y.clone()
if args.variant == "start":
    with torch.no_grad():
        y = estimate_at(y)
if args.off_at == 0:  # first guess only
    with torch.no_grad():
        y, moments, step_size = hand_over(estimate_at(y))
checks, curves, began = [], {"val": [], "test": []}, time.time()
for step in range(1, args.steps + 1):
    off = args.off_at is not None and step > args.off_at  # denoiser taken out: y is the latent point of the network
    if off:
        estimate = y
        through = diffusion_gradient(bench, shift, y, a, base, *task["batch"]())[0]
    elif args.variant == "full":
        variable = y.requires_grad_()
        estimate = estimate_at(variable)
        grad = sum(diffusion_gradient(bench, shift, estimate.detach(), a, base, *task["batch"]())[0]
                   for _ in range(args.batch_times)) / args.batch_times
        through, = torch.autograd.grad((estimate * grad).sum(), variable)  # J^T g
    else:
        with torch.no_grad():
            estimate = y if args.variant == "start" else estimate_at(y)
        grad, loss = diffusion_gradient(bench, shift, estimate, a, base, *task["batch"]())
        through = grad
        if args.variant == "frozen":
            variable = y0.clone().requires_grad_()
            through, = torch.autograd.grad((estimate_at(variable) * grad).sum(), variable)  # J(y0)^T g
    with torch.no_grad():
        direction = adam_direction(through, moments, args.momentum)
        if args.rule == "chunks" and not off:
            mean_grad.lerp_(through, 1 - args.momentum)
            direction = mean_grad / mean_grad.pow(2).mean(2, keepdim=True).sqrt().clamp_min(1e-12)
        fade = 0.5 * (1 + math.cos(math.pi * (step - 1) / args.steps)) if args.decay else 1.0
        if off and args.off_warmup:
            fade = min(1.0, (step - args.off_at) / args.off_warmup)
        y = y.detach() - fade * step_size * direction
        if off and args.off_shell and step <= SHELL_STEPS:
            y = on_shell(y)
        total, result = running_mean(total, estimate.detach(), step * ones, args.average)
        if step == args.off_at:  # hand-over: the network estimated at this step
            y, moments, step_size = hand_over(estimate)
        if step % EVAL_EVERY == 0:
            checks.append(step)
            weights = network_weights(bench, latent_point(shift, a, result), base)
            for part in curves:
                curves[part].append(task["accuracy"][part](weights))
seconds = time.time() - began

curves = {part: torch.stack(curve).cpu() for part, curve in curves.items()}  # [checks, runs]
steps = {part: first_crossing(curve, checks) for part, curve in curves.items()}
at = [curves["test"][checks.index(mark)].mean().item() for mark in args.marks if mark <= args.steps]
print(f"{args.run}, training step {state['step']}; "
      f"{'tasks from held-out CIFAR-100 classes' if args.heldout else outside or 'CIFAR-10'}, "
      f"seeds {seeds[0]}-{seeds[-1]}; {1000 * seconds / args.steps:.0f} ms per step for {len(seeds)} networks, checks included")
print("variant, level | rule and step | to 66 %, held-out images: median (reached) | to 66 %, test images: median (reached) | "
      "accuracy at " + " / ".join(str(mark) for mark in args.marks if mark <= args.steps))
print(f"{args.variant}{', labels permuted' if args.permute else ''}, {args.level:g} | {args.rule} {args.lr:g}"
      + ("" if args.momentum == 0.9 else f", gradient mean {args.momentum:g}") + f" | {median(steps['val']):6.0f} "
      f"({sum(s < math.inf for s in steps['val'])}) | {median(steps['test']):6.0f} ({sum(s < math.inf for s in steps['test'])}) | "
      + " / ".join(f"{value:.1f}" for value in at), flush=True)

name = (f"through_denoiser_{args.run}_level{args.level:g}_{args.rule}{args.lr:g}" + ("" if args.average == 0.99 else f"_mean{args.average:g}")
        + ("" if args.momentum == 0.9 else f"_momentum{args.momentum:g}") + (f"_decay{args.steps}" if args.decay else "")
        + ("" if args.off_at is None else f"_off{args.off_at}_lr{args.off_lr:g}" + (f"_warm{args.off_warmup}" if args.off_warmup else "") + ("_shell" if args.off_shell else ""))
        + ("_heldout" if args.heldout else "") + (f"_{outside}" if outside else "") + ("" if args.batch_times == 1 else f"_batches{args.batch_times}")
        + ("" if args.variant == "full" else f"_{args.variant}") + ("_permuted" if args.permute else "")
        + (f"_{args.tag}" if args.tag else ""))
torch.save({"seeds": seeds, "checks": checks, "curves": curves}, ROOT / "results" / f"{name}_curves.pt")
(ROOT / "results" / f"{name}.json").write_text(json.dumps(
    {"run": args.run, "training_step": state["step"], "seeds": seeds, "level": args.level, "rule": args.rule, "lr": args.lr,
     "average": args.average, "steps": args.steps, "variant": args.variant, "permute": args.permute,
     "off_at": args.off_at, "off_lr": args.off_lr, "off_warmup": args.off_warmup, "off_shell": args.off_shell,
     "val_steps": steps["val"], "test_steps": steps["test"],
     "marks": args.marks, "test_accuracy_at_marks": at, "ms_per_step": 1000 * seconds / args.steps}, indent=1))

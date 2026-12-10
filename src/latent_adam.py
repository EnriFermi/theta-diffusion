"""Theta's latent optimization (the baseline) on CIFAR-10, optionally preceded by S steps of a Plan A denoiser.

The setup of Theta's authors: SmallCNN, batch 128, one step = one gradient, accuracy every 10 steps. Every row of the
output is computed on the same seeds (every run has its own initialization w0 and its own order of batches).

The baseline is the row S = 0: Adam on Theta latents z from the anchors z = a = shell(encode(w0)), weights =
base + decode(shell(z)), z put back on the sphere after each of the first 1,500 steps (benchmark.adam_run, method
"sphere"), learning rate 0.03 by default, --steps steps in total.
--average b1 b2 ...: extra rows for every b, where accuracy is measured not at the current point but at a running
mean of the latents shell(z) with coefficient b (benchmark.adam_run, average; Adam itself is unchanged). This shows how
much the end of the path is limited by batch noise.
--no-model: only the baseline rows, no checkpoint is needed.
--lr: Adam's learning rate in every row instead of the authors' 0.03 (the first row, which the others are compared
with, then uses it too). --momentum: Adam's first-moment coefficient beta1 (0.9 by default) of the S = 0 rows.
--heldout: instead of CIFAR-10, tasks from the held-out CIFAR-100 classes (benchmark.group_tasks, one task per seed;
tasks and batch order are fixed by the first seed). Settings are chosen on these tasks and then checked on CIFAR-10.
These tasks have no held-out part (both step columns use the test images of the task's classes), and the 66 %
threshold means nothing for them: look at the accuracy at the marks.
--svhn: SVHN instead of CIFAR-10 (benchmark.load_svhn; data/svhn/svhn.pt is made by src/prepare_svhn.py).
--other: another image dataset instead of CIFAR-10 (mnist, fashion_mnist, kmnist, eurosat; src/prepare_other_images.py).
--decay: cosine decay of the baseline's learning rate to zero over --steps steps.
--tag: a suffix of the result file names.

Rows with S > 0 are the Plan A hybrid: the first S steps are made by a trained denoiser used as an optimizer from w0
(diffusion.optimize, through benchmark.run_diffusion; a model without its own states runs the reverse process from
noise instead), then the baseline Adam continues from the reached point up to --steps steps in total, with the same
order of batches. S equal to --steps is the whole path made by the denoiser, without the Adam part. These rows need a
checkpoint runs/<run>/checkpoint.pt (--run).

Printed for every row: the median total number of steps to 66 % on the held-out part of CIFAR-10 (choose S by it) and
on the test images, how many runs got there, the paired difference with the first row over runs (how many steps
earlier; mean and standard error over the runs where both got there) and the mean test accuracy at the marks of the
total number of steps.

    python src/latent_adam.py --no-model --lr 0.05 --average 0.98 --seeds 4001 4050 --steps 3000 --tag final
    python src/latent_adam.py --run own30 --switch 10 30 100 300 --seeds 3001 3050
Output: results/latent_adam_<run>....json and the accuracy curves of every row next to it, ..._curves.pt
"""
import argparse
import json
import math
from pathlib import Path

import torch

from benchmark import (adam_run, anchors, cifar10_task, group_tasks, initial_weights, load_benchmark, load_svhn, median,
                       run_diffusion)
from tasks import TRAIN_POOL
from diffusion import ADAM_STEP, Denoiser, level_from_loss

ROOT = Path(__file__).resolve().parents[1]
SIZES = {30: dict(width=512, depth=10, heads=8), 85: dict(width=768, depth=12, heads=12),
         300: dict(width=1024, depth=24, heads=16)}  # as in train.py

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--run", default="authors", help="folder runs/<name> with checkpoint.pt")
parser.add_argument("--switch", type=int, nargs="*", default=[10, 30, 100, 300],
                    help="steps of the trained optimizer (S); multiples of 10")
parser.add_argument("--average", type=float, nargs="*", default=[],
                    help="coefficients of the running mean of the baseline's points")
parser.add_argument("--no-model", action="store_true", help="only the baseline (no checkpoint)")
parser.add_argument("--heldout", action="store_true",
                    help="tasks from the held-out CIFAR-100 classes instead of CIFAR-10")
parser.add_argument("--svhn", action="store_true", help="SVHN instead of CIFAR-10 (benchmark.load_svhn)")
parser.add_argument("--other", default=None,
                    help="another image dataset instead of CIFAR-10: mnist, fashion_mnist, kmnist, eurosat "
                         "(src/prepare_other_images.py)")
parser.add_argument("--train-classes", choices=["single", "union", "coarse"], default=None,
                    help="instead of CIFAR-10, tasks from the training CIFAR-100 classes (0..79), one task per seed: a "
                         "label is one class, a random union of three classes, or three classes of one coarse category. "
                         "Not a held-out check: shows how the start depends on the structure of the labels")
parser.add_argument("--guidance", type=float, default=1.0,
                    help="w: amplification of what the task gradient contributed to the model's estimate "
                         "(diffusion.optimize, guidance)")
parser.add_argument("--blind", action="store_true",
                    help="the model does not see the task gradient (diffusion.optimize, blind): what remains is the "
                         "knowledge of the set of networks and the Adam step inside the step. Reference row 'the same "
                         "knowledge without the gradient'")
parser.add_argument("--start-mean", default=None,
                    help="run: the baseline starts not from the initialization z = a but from z = a + m, m being the "
                         "mean offset of the networks of the training set (from the checkpoint of this run). Reference "
                         "row 'the same knowledge of the set without the model': a learned initialization and a tuned "
                         "Adam")
parser.add_argument("--drift-scale", type=float, default=1.0,
                    help="multiplier of the Adam step of a model trained with train.py --adam-step")
parser.add_argument("--lr", type=float, default=None,
                    help="Adam's learning rate of the baseline (0.03 by default)")
parser.add_argument("--momentum", type=float, default=0.9, help="Adam's first moment coefficient of the baseline")
parser.add_argument("--decay", action="store_true",
                    help="the baseline's Adam learning rate decays to zero by a cosine over --steps steps (comparison at "
                         "the end of a full run)")
parser.add_argument("--lr-late", type=float, nargs=2, default=None,
                    help="a step number and the baseline's Adam learning rate after it (for example 300 0.09): a "
                         "learning rate that grows after the start")
parser.add_argument("--clock-scale", type=float, default=1.0,
                    help="multiplier of the noise level that the clock assigns to a state from its batch loss")
parser.add_argument("--clock-power", type=float, default=None,
                    help="power p: the clock level t is replaced by T (t / T)^p, T being the top level of the clock; "
                         "by default as in training")
parser.add_argument("--clock-floor", type=float, default=None,
                    help="fraction f: the clock level after the power is at least f t; by default as in training")
parser.add_argument("--evidence", type=float, default=None,
                    help="k0: the noise level of a state is set not by the batch loss but by the number of steps made "
                         "k, sigma_k^2 = sigma_0^2 k0 / (k0 + k) (diffusion.level_from_steps); sigma_0 is the measured "
                         "clock level at loss ln 10 (the initialization of a ten-class task); by default as in training")
parser.add_argument("--innovation", action="store_true",
                    help="the new state is the input point plus the difference of the estimates with and without the "
                         "gradient (diffusion.optimize)")
parser.add_argument("--own-adam", type=float, default=None,
                    help="Adam on top of the model's predictions (diffusion.optimize, own_adam): learning rate as a "
                         "fraction of the authors' 0.03")
parser.add_argument("--own-adam-gradient-part", action="store_true",
                    help="with --own-adam: only what the gradient contributed to the estimate goes into Adam (the "
                         "estimate without the gradient minus the one with it)")
parser.add_argument("--own-adam-pinned", action="store_true",
                    help="with --own-adam: the step length is exactly the length of the Adam step on the gradients, "
                         "the direction is the mean of the predictions")
parser.add_argument("--own-adam-longer", action="store_true",
                    help="with --own-adam: the model makes the step itself while it is longer than the Adam step on "
                         "top of its predictions")
parser.add_argument("--batch-times", type=int, default=1,
                    help="how many times larger the baseline's batch (128 images) is: the limit set by batch noise")
parser.add_argument("--state-average", type=float, default=None,
                    help="accuracy of the trained optimizer measured at the mean of its states with this coefficient "
                         "(by default as in training)")
parser.add_argument("--seeds", type=int, nargs=2, default=[3001, 3050], help="first and last seed")
parser.add_argument("--tag", default="", help="suffix of the result file names")
parser.add_argument("--steps", type=int, default=4000, help="total steps")
parser.add_argument("--marks", type=int, nargs="*", default=[300, 1000, 2000, 3000],
                    help="marks of the total number of steps at which accuracy is printed; multiples of 10")
args = parser.parse_args()

bench = load_benchmark("theta-200M", "cuda")
outside = "svhn" if args.svhn else args.other  # a task from another image dataset instead of CIFAR-10
if outside:
    load_svhn(bench, outside)
seeds = list(range(args.seeds[0], args.seeds[1] + 1))
if args.no_model:
    args.switch, state = [], {"step": 0}
else:
    state = torch.load(ROOT / "runs" / args.run / "checkpoint.pt", map_location="cuda")
    denoiser = Denoiser(**SIZES[state["size"]], memory=state["args"].get("memory", False)).cuda()
    denoiser.load_state_dict(state["ema"])
    # the clock (batch loss -> noise level) before the power, floor and law set in training
    measured = state.get("clock_measured", state.get("clock"))
    # a model without its own states (train_node.py): the first S steps are the reverse process from noise
    if measured is None:
        model = {**state["shift"], "denoiser": denoiser.eval(), "schedule": state.get("schedule"),
                 "gradient_point": state["args"].get("gradient_point", "noisy")}
    else:
        levels = measured["t"]
        power = state["args"].get("clock_power", 1.0) if args.clock_power is None else args.clock_power
        share = state["args"].get("clock_floor", 0.0) if args.clock_floor is None else args.clock_floor
        model = {**state["shift"], "denoiser": denoiser.eval(), "schedule": state.get("schedule"),
                 "clock": {"loss": measured["loss"],
                           "t": torch.maximum(args.clock_scale * levels[-1] * (levels / levels[-1]) ** power,
                                              share * levels)},
                 "drift": args.drift_scale * ADAM_STEP / state["shift"]["scale"] if state["args"].get("adam_step") else None,
                 "average": args.state_average or state["args"].get("state_average") or None,
                 "floor": ADAM_STEP / state["shift"]["scale"] if state["args"].get("step_floor") else None}
        model["innovation"] = args.innovation or state["args"].get("innovation", False)
        model["blind"] = args.blind
        # trained with Adam on top of its predictions: checked the same way by default
        trained = state["args"].get("own_adam")
        if args.own_adam is not None or trained:
            model["own_adam"] = {"step": (args.own_adam or trained) * ADAM_STEP / state["shift"]["scale"],
                                 "longer": args.own_adam_longer or args.own_adam is None,
                                 "gradient_part": args.own_adam_gradient_part,
                                 "pinned": args.own_adam_pinned or (args.own_adam is None
                                                                    and state["args"].get("own_adam_pinned", False))}
        evidence = state["args"].get("evidence") if args.evidence is None else args.evidence
        if evidence is not None:
            start = level_from_loss(torch.tensor([math.log(10)], device="cuda"), measured)
            model["clock"] = {"k0": torch.tensor(evidence, device="cuda"), "sigma": torch.sin(start * math.pi / 2)}


def curves_of(switch, average=0.0):
    """Accuracy [checks, runs] at steps 0, 10, ..., --steps (total steps) for the held-out part and the test images."""
    if args.heldout or args.train_classes:
        task = (group_tasks(bench, len(seeds), seeds[0]) if args.heldout else
                group_tasks(bench, len(seeds), seeds[0], TRAIN_POOL, sizes=(1 if args.train_classes == "single" else 3,),
                            coarse=args.train_classes == "coarse"))
        task["accuracy"]["val"] = task["accuracy"]["test"]
    else:
        task = cifar10_task(bench, seeds, data=outside or "cifar10")
    if args.batch_times > 1:
        small = task["batch"]
        task["batch"] = lambda: tuple(torch.cat(part, 1) for part in zip(*[small() for _ in range(args.batch_times)]))
    if switch == 0:
        a, base = anchors(bench, initial_weights(seeds))
        if args.start_mean:
            a = a + torch.load(ROOT / "runs" / args.start_mean / "checkpoint.pt", map_location="cuda")["shift"]["mean"]
        return adam_run(bench, task, "sphere", args.steps, {"z": a, "base": base}, stop=False, average=average,
                        lr=args.lr, late=args.lr_late and (int(args.lr_late[0]), args.lr_late[1]),
                        momentum=args.momentum, decay=args.decay)["curves"]
    head = run_diffusion(bench, model, switch, task, seeds, guidance=args.guidance)
    if switch == args.steps:  # the whole path is made by the trained optimizer
        return head["curves"]
    tail = adam_run(bench, task, "sphere", args.steps - switch, {"z": head["z"], "base": head["base"]}, stop=False,
                    average=average, lr=args.lr)
    return {part: torch.cat([head["curves"][part], tail["curves"][part][1:]]) for part in ("val", "test")}


def crossing(curve):
    """First step (total steps) at which a run's accuracy is at least 66 %; infinity if it never gets there."""
    hit = curve >= 66.0
    return [10 * i if reached else math.inf for i, reached in zip(hit.float().argmax(0).tolist(), hit.any(0).tolist())]


print(f"{args.run}, training step {state['step']}; seeds {seeds[0]}-{seeds[-1]}, total steps {args.steps}")
print("S | to 66 %, held-out part: median (reached) | to 66 %, test: median (reached) | earlier than the baseline "
      "by, steps (test) | accuracy at " + " / ".join(str(mark) for mark in args.marks))
results, base, saved = {}, None, {}
for switch, average in [(S, b) for b in [0.0] + args.average for S in [0] + args.switch]:
    curves = curves_of(switch, average)
    steps = {part: crossing(curves[part]) for part in ("val", "test")}
    if base is None:
        base = steps
    both = [(b, s) for b, s in zip(base["test"], steps["test"]) if b < math.inf and s < math.inf]
    gain = torch.tensor([b - s for b, s in both], dtype=torch.float32)
    at = [curves["test"][mark // 10].mean().item() for mark in args.marks]
    name = f"{switch:3d}" if average == 0 else f"{switch:3d}, average {average}"
    results[name.strip()] = {"val_steps": steps["val"], "test_steps": steps["test"], "test_accuracy_at_marks": at}
    # accuracy [checks every 10 steps, runs]
    saved[name.strip()] = {part: curves[part].cpu() for part in ("val", "test")}
    print(f"{name} | {median(steps['val']):6.0f} ({sum(s < math.inf for s in steps['val'])}) | "
          f"{median(steps['test']):6.0f} ({sum(s < math.inf for s in steps['test'])}) | "
          f"{gain.mean():+6.0f} ± {gain.std() / max(len(gain), 1) ** 0.5:.0f} ({len(gain)} runs) | "
          + " / ".join(f"{value:.1f}" for value in at), flush=True)

name = (f"latent_adam_{args.run}" + ("_heldout" if args.heldout else "") + (f"_{outside}" if outside else "")
        + (f"_{args.train_classes}" if args.train_classes else "") + ("" if args.lr is None else f"_lr{args.lr}")
        + (f"_decay{args.steps}" if args.decay else "") + ("" if args.momentum == 0.9 else f"_momentum{args.momentum}")
        + ("" if args.lr_late is None else f"_late{int(args.lr_late[0])}_{args.lr_late[1]}")
        + ("" if args.clock_scale == 1 else f"_clock{args.clock_scale}")
        + ("" if args.clock_power is None else f"_power{args.clock_power}")
        + ("" if args.clock_floor is None else f"_floor{args.clock_floor}")
        + ("" if args.evidence is None else f"_evidence{args.evidence}")
        + ("_innovation" if args.innovation else "")
        + ("" if args.own_adam is None else f"_ownadam{args.own_adam}" + ("_longer" if args.own_adam_longer else "")
           + ("_gradpart" if args.own_adam_gradient_part else "") + ("_pinned" if args.own_adam_pinned else ""))
        + ("" if args.drift_scale == 1 else f"_drift{args.drift_scale}")
        + ("" if args.state_average is None else f"_mean{args.state_average}")
        + ("_blind" if args.blind else "") + (f"_{args.tag}" if args.tag else ""))
torch.save({"seeds": seeds, "curves": saved}, ROOT / "results" / f"{name}_curves.pt")
(ROOT / "results" / f"{name}.json").write_text(json.dumps(
    {"run": args.run, "training_step": state["step"], "seeds": seeds, "steps": args.steps, "marks": args.marks,
     "by_switch": results}, indent=1))

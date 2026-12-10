"""The step rules of through_denoiser.py applied directly to the latents, with no denoiser (controls of the post).

The variable y lives in the same coordinates as in through_denoiser.py: z = a + m + d y, starting at y = -m / d (the
initialization itself); m and d are taken from the checkpoint given by --run. Each step computes the mini-batch
gradient at y itself and moves y; no projection onto the sphere. Accuracy is measured on the network decoded from a
running mean of the states y (coefficient 0.99, corrected for the start).

Step rules (--rule):
    adam    Adam (moments 0.9 and 0.999), step multiplier * 0.05 in the units of the latent vectors;
    chunks  a running mean of the gradients (coefficient 0.9), each of the 126 chunks divided by its own root mean
            square; a step of length multiplier * 0.05 in the units of the latent vectors; no second moments.

Used in the post for "the same Adam step without the model" (figure "How much denoising?", noise level 0) and for "drop the denoiser, keep
the step rule" (figure "Take it apart", best of six lengths):
    python src/step_rule_without_denoiser.py --run node_26295 --rule adam --multiplier 1
    for m in 0.09 0.125 0.18 0.25 0.36 0.5; do python src/step_rule_without_denoiser.py --run node_26295 --rule chunks --multiplier $m; done
Output: a summary line, results/step_rule_without_denoiser_<run>_<rule><multiplier>.json and the curves, ..._curves.pt
"""
import argparse
import json
from pathlib import Path

import torch

from benchmark import EVAL_EVERY, anchors, cifar10_task, diffusion_gradient, first_crossing, initial_weights, latent_point, load_benchmark, network_weights
from diffusion import adam_direction, no_moments, running_mean

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--run", default="node_26295", help="folder runs/<name> whose checkpoint gives m and d")
parser.add_argument("--rule", default="adam", choices=["adam", "chunks"], help="step rule (see above)")
parser.add_argument("--multiplier", type=float, default=1.0, help="step length = multiplier * 0.05 latent units")
parser.add_argument("--steps", type=int, default=4000)
args = parser.parse_args()
kind, length, steps = {"adam": "adam", "chunks": "token"}[args.rule], args.multiplier, args.steps
bench = load_benchmark("theta-200M", "cuda")
shift = torch.load(ROOT / "runs" / args.run / "checkpoint.pt", map_location="cuda")["shift"]
unit = length * 0.05 / shift["scale"]

seeds = list(range(3001, 3017))
task = cifar10_task(bench, seeds)
a, base = anchors(bench, initial_weights(seeds, "cuda"))
y = (-shift["mean"] / shift["scale"]).expand(len(seeds), *a.shape[1:]).clone()
ones, moments, total = torch.ones(len(seeds), device="cuda"), no_moments(y), torch.zeros_like(y)
mean_grad = torch.zeros_like(y)
size = lambda g, dims: g.pow(2).mean(dims, keepdim=True).sqrt().clamp_min(1e-12)
checks, curves = [], {"val": [], "test": []}
with torch.no_grad():
    for step in range(1, steps + 1):
        grad, loss = diffusion_gradient(bench, shift, y, a, base, *task["batch"]())
        direction = adam_direction(grad, moments)
        mean_grad.lerp_(grad, 0.1)
        if kind == "adam":
            push = unit * direction
        else:
            push = unit * mean_grad / size(mean_grad, (2,))
        y = y - push
        total, result = running_mean(total, y, moments["count"], 0.99)
        if step % EVAL_EVERY == 0:
            checks.append(step)
            weights = network_weights(bench, latent_point(shift, a, result), base)
            for part in curves:
                curves[part].append(task["accuracy"][part](weights))
curves = {part: torch.stack(c).cpu() for part, c in curves.items()}
crossing = {part: sorted(first_crossing(c, checks)) for part, c in curves.items()}
middle = lambda xs: 0.5 * (xs[(len(xs) - 1) // 2] + xs[len(xs) // 2])
reached = lambda xs: sum(x < float("inf") for x in xs)
marks = " / ".join(f"{curves['test'][checks.index(mark)].mean():.1f}" for mark in (300, 1000, 2000, 3000) if mark <= steps)
print("rule x multiplier | to 66 %: held-out images (reached) / test images (reached) | test accuracy at 300 / 1000 / 2000 / 3000")
print(f"{args.rule} × {length:g} | {middle(crossing['val']):.0f} ({reached(crossing['val'])}) / {middle(crossing['test']):.0f} ({reached(crossing['test'])}) | {marks}", flush=True)

name = f"step_rule_without_denoiser_{args.run}_{args.rule}{length:g}"
torch.save({"seeds": seeds, "checks": checks, "curves": curves}, ROOT / "results" / f"{name}_curves.pt")
(ROOT / "results" / f"{name}.json").write_text(json.dumps(
    {"run": args.run, "seeds": seeds, "rule": args.rule, "multiplier": length, "steps": steps,
     "val_steps": first_crossing(curves["val"], checks), "test_steps": first_crossing(curves["test"], checks)}, indent=1))

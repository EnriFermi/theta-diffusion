"""Wall-clock time of one step on an idle GPU: Theta's latent optimization (the mini-batch gradient through Theta's
decoder and an Adam step on the latents) and a step through the denoiser (the same gradient plus a forward and a
backward pass of the denoiser). No accuracy checks inside; mean over --steps steps after 30 warm-up steps.

    python src/step_time.py --nets 1 50 --runs base_16x64 node_26295
"""
import argparse
import time
from pathlib import Path

import torch

from benchmark import anchors, cifar10_task, diffusion_gradient, initial_weights, load_benchmark
from diffusion import Denoiser, adam_direction, clean_estimate, no_moments, schedule

ROOT = Path(__file__).resolve().parents[1]
SIZES = {30: dict(width=512, depth=10, heads=8), 300: dict(width=1024, depth=24, heads=16)}
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--nets", type=int, nargs="+", default=[1, 50], help="how many networks are computed as one batch")
parser.add_argument("--steps", type=int, default=100)
parser.add_argument("--runs", nargs="+", default=["base_16x64", "node_26295"])
args = parser.parse_args()
bench = load_benchmark("theta-200M", "cuda")


def timed(step, warm=30):
    for _ in range(warm):
        step()
    torch.cuda.synchronize()
    began = time.time()
    for _ in range(args.steps):
        step()
    torch.cuda.synchronize()
    return 1000 * (time.time() - began) / args.steps


states = {run: torch.load(ROOT / "runs" / run / "checkpoint.pt", map_location="cuda") for run in args.runs}
for run, state in states.items():
    shown = {key: state["args"].get(key) for key in ["batch", "lr", "function_weight", "accumulate", "grow_zoo", "hours",
                                                     "t_power", "warmup", "size"] if key in state["args"]}
    print(f"{run}: training step {state['step']}, {sum(v.numel() for v in state['ema'].values()) / 1e6:.0f} million parameters, "
          f"training hours {state.get('hours', float('nan')):.2f}, processes {state.get('world')}, settings {shown}", flush=True)
shift = next(iter(states.values()))["shift"]
print(f"{torch.cuda.get_device_name(0)}; ms per step, mean over {args.steps} steps after 30 warm-up steps")
for nets in args.nets:
    seeds = list(range(4001, 4001 + nets))
    task = cifar10_task(bench, seeds)
    a, base = anchors(bench, initial_weights(seeds, "cuda"))
    ones = torch.ones(nets, device="cuda")
    start = (-shift["mean"] / shift["scale"]).expand(nets, *a.shape[1:]).clone()

    box = {"y": start.clone(), "moments": no_moments(start)}
    def authors():
        grad, _ = diffusion_gradient(bench, shift, box["y"], a, base, *task["batch"]())
        box["y"] = box["y"] - 0.05 / shift["scale"] * adam_direction(grad, box["moments"])
    row = [f"latent optimization {timed(authors):.1f}"]

    for run, state in states.items():
        denoiser = Denoiser(**SIZES[state["size"]], memory=state["args"].get("memory", False)).cuda().eval().requires_grad_(False)
        denoiser.load_state_dict(state["ema"])
        table = state.get("schedule")
        t = 0.4 * ones
        alpha = schedule(t, table)[0][:, None, None]
        box = {"y": start.clone(), "moments": no_moments(start)}
        def through():
            variable = box["y"].requires_grad_()
            x = alpha * variable
            with torch.autocast("cuda", torch.bfloat16):
                out = denoiser(x, t, torch.zeros_like(x), ones, a, bench["place"], 0 * ones, torch.zeros_like(x)).float()
            estimate = clean_estimate(out, x, t, table)
            grad = diffusion_gradient(bench, state["shift"], estimate.detach(), a, base, *task["batch"]())[0]
            back, = torch.autograd.grad((estimate * grad).sum(), variable)
            with torch.no_grad():
                box["y"] = box["y"].detach() - 0.075 / state["shift"]["scale"] * adam_direction(back, box["moments"])
        row.append(f"through the denoiser {run} {timed(through):.1f}")
        del denoiser
    print(f"{nets} networks in one batch: " + "; ".join(row), flush=True)

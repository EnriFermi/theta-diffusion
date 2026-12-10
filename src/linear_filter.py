"""Control "it is just linear shrinkage": the method of through_denoiser.py with the diffusion denoiser replaced by the
best linear denoiser for a Gaussian with the covariance of the zoo (a Wiener filter).

X are the normalized displacements of the zoo solutions, (z - z_start - m) / d, flattened to vectors of 16,128 numbers;
Sigma = X^T X / N = V diag(lambda) V^T. The best linear estimate of the clean point from x_t = alpha x_0 + sigma eps when
x_0 ~ N(0, Sigma) is x̂_0 = V diag(alpha lambda / (alpha^2 lambda + sigma^2)) V^T x_t. The filter is linear and
symmetric, so the gradient passed back through it is J^T g = alpha W g. Everything else is as in through_denoiser.py:
the loss at x̂_0(alpha y), an Adam step 0.05 on y, accuracy at a running mean of the estimates (0.99), CIFAR-10,
seeds 3001-3016. m and d come from the checkpoint --run (the post: base_16x64, the 30M denoiser). The filter does not
see the initialization; the denoiser does. With N < 16,128 networks the covariance is singular and the filter sets
every direction outside the span of the zoo solutions to zero.

    python src/linear_filter.py --zoo zoo/train --networks 8192 --level 0.2      # zoo/train of the 300M model (section 4.2 of docs/REPRODUCE.md)
Output: a summary line, results/linear_filter_<networks>_level<t>.json and the curves, ..._curves.pt
"""
import argparse
import json
from pathlib import Path

import torch

from benchmark import EVAL_EVERY, anchors, cifar10_task, diffusion_gradient, first_crossing, initial_weights, latent_point, load_benchmark, network_weights
from diffusion import adam_direction, no_moments, running_mean, schedule

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--zoo", required=True,
                    help="folder with the zoo shards shard_*.pt; the post used a zoo of more than 8,192 networks (the "
                         "zoo of the 300M model); with fewer, all are used and the file name shows how many")
parser.add_argument("--networks", type=int, default=8192, help="how many zoo networks define the covariance")
parser.add_argument("--level", type=float, default=0.2, help="noise level t")
parser.add_argument("--run", default="base_16x64", help="folder runs/<name> whose checkpoint gives m and d")
args = parser.parse_args()
zoo_path, count, level = ROOT / args.zoo, args.networks, args.level
steps = 3000
bench = load_benchmark("theta-200M", "cuda")
state = torch.load(ROOT / "runs" / args.run / "checkpoint.pt", map_location="cuda")
shift = state["shift"]
del state

rows = []
for path in sorted(Path(zoo_path).glob("shard_*.pt")):
    shard = torch.load(path, map_location="cuda")
    rows.append(((shard["z"].float() - shard["z_start"].float() - shift["mean"]) / shift["scale"]).flatten(1))
    if sum(len(r) for r in rows) >= count:
        break
X = torch.cat(rows)[:count]
_, S, Vh = torch.linalg.svd(X, full_matrices=False)
lam = S ** 2 / len(X)  # eigenvalues of the covariance; zero outside the linear span of the zoo solutions
print(f"linear estimate from {len(X)} zoo networks; eigenvalues: largest {lam[0]:.2f}, sum {lam.sum():.0f} "
      f"(16,128 coordinates), half of the sum from the first {int((lam.cumsum(0) < lam.sum() / 2).sum()) + 1}", flush=True)


def wiener(x, t):
    """x̂_0 for x_t [networks, 126, 128] at level t [networks]."""
    alpha, sigma = (part[:, None] for part in schedule(t))
    gain = alpha * lam / (alpha ** 2 * lam + sigma ** 2)
    return (((x.flatten(1) @ Vh.T) * gain) @ Vh).view_as(x)


seeds = list(range(3001, 3017))
task = cifar10_task(bench, seeds)
a, base = anchors(bench, initial_weights(seeds, "cuda"))
y = (-shift["mean"] / shift["scale"]).expand(len(seeds), *a.shape[1:]).clone()
ones, moments, total = torch.ones(len(seeds), device="cuda"), no_moments(y), torch.zeros_like(y)
unit = 0.05 / shift["scale"]
checks, curves = [], {"val": [], "test": []}
with torch.no_grad():
    for step in range(1, steps + 1):
        t = level * ones
        alpha = schedule(t)[0][:, None, None]
        estimate = wiener(alpha * y, t)
        grad, loss = diffusion_gradient(bench, shift, estimate, a, base, *task["batch"]())
        y = y - unit * adam_direction(alpha * wiener(grad, t), moments)  # the filter is linear and symmetric: J^T g = alpha W g
        point = estimate
        total, result = running_mean(total, point, moments["count"], 0.99)
        if step % EVAL_EVERY == 0:
            checks.append(step)
            weights = network_weights(bench, latent_point(shift, a, result), base)
            for part in curves:
                curves[part].append(task["accuracy"][part](weights))
curves = {part: torch.stack(c).cpu() for part, c in curves.items()}
crossing = {part: sorted(first_crossing(c, checks)) for part, c in curves.items()}
middle = lambda xs: 0.5 * (xs[(len(xs) - 1) // 2] + xs[len(xs) // 2])
reached = lambda xs: sum(x < float("inf") for x in xs)
marks = " / ".join(f"{curves['test'][checks.index(mark)].mean():.1f}" for mark in (100, 300, 1000, 2000, 3000))
print("level | to 66 %: held-out images (reached) / test images (reached) | test accuracy at 100 / 300 / 1000 / 2000 / 3000")
print(f"linear estimate, {level:g} | {middle(crossing['val']):.0f} ({reached(crossing['val'])}) / "
      f"{middle(crossing['test']):.0f} ({reached(crossing['test'])}) | {marks}", flush=True)

name = f"linear_filter_{len(X)}_level{level:g}"
torch.save({"seeds": seeds, "checks": checks, "curves": curves}, ROOT / "results" / f"{name}_curves.pt")
(ROOT / "results" / f"{name}.json").write_text(json.dumps(
    {"networks": len(X), "level": level, "run": args.run, "seeds": seeds, "steps": steps,
     "val_steps": first_crossing(curves["val"], checks), "test_steps": first_crossing(curves["test"], checks)}, indent=1))

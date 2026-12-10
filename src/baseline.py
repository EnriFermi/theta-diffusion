"""The reference numbers of Theta's notebook: in how many steps Adam brings the small CNN to 66 % on CIFAR-10.

Methods (all runs of one method go as one batch, one network per seed):
  weights  Adam on the weights, lr 0.003 (the setting of NiNo)
  latent   Adam on the latent vectors, weights = w0 + decode(z) - decode(z0)
  shell    the same, but z on the sphere of radius sqrt(128); for the first 1,500 steps it is put back on the sphere
  direct   weights = decode(shell(z)) without the correction for the initial weights, z0 = encode(w0)
  noise    weights = decode(shell(z)), z0 drawn from the standard normal distribution

    python src/baseline.py --methods weights shell --seeds 10
The reference curves for the checks during training (seeds 1001-1010, files with the suffix _seeds1001):
    python src/baseline.py --first-seed 1001 --methods weights shell --full --steps 10000
Besides the accuracy on the test images, the accuracy on the held-out part of CIFAR-10 is saved (file ..._val.pt).
"""
import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from latent import decode, encode, load_theta, shell
from tasks import SmallCNN, benchmark_cifar10, benchmark_cifar10_val, forward_many, test_accuracy

TARGET = 66.0
BATCH = 128
EVAL_EVERY = 10
SHELL_STEPS = 1500
RESULTS = Path(__file__).resolve().parents[1] / "results"

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--methods", nargs="+", default=["weights", "shell"])
parser.add_argument("--seeds", type=int, default=10)
parser.add_argument("--first-seed", type=int, default=2001, help="seeds of the runs: first-seed, first-seed + 1, ...")
parser.add_argument("--steps", type=int, default=10_000)
parser.add_argument("--latent-lr", type=float, default=0.03)
parser.add_argument("--backbone", default="theta-200M")
parser.add_argument("--full", action="store_true", help="do not stop at 66 %%, run all the steps")
args = parser.parse_args()

device = "cuda"
x_train, y_train, x_test, y_test = benchmark_cifar10(device)
network = SmallCNN().to(device)
seeds = [args.first_seed + i for i in range(args.seeds)]
suffix = "" if args.first_seed == 2001 else f"_seeds{args.first_seed}"  # the reference seeds 2001-2010 have no suffix
x_val, y_val = benchmark_cifar10_val(device)
w0 = []
for seed in seeds:
    torch.manual_seed(seed)
    w0.append({name: p.detach().clone() for name, p in SmallCNN().to(device).named_parameters()})
w0 = {name: torch.stack([w[name] for w in w0]) for name in w0[0]}
theta = load_theta(network, args.backbone, device)
print(f"{theta['weights']} weights, {theta['tokens']} Theta chunks, {len(seeds)} runs per method")

summary = {}
for method in args.methods:
    if method == "weights":
        params = {name: value.clone().requires_grad_() for name, value in w0.items()}
        weights_of = lambda: params
        optimizer = torch.optim.Adam(params.values(), lr=0.003)
    else:
        z0 = torch.randn(len(seeds), theta["tokens"], 128, device=device) if method == "noise" else encode(theta, w0)
        z = (z0 if method == "latent" else shell(z0)).clone().requires_grad_()
        on_shell = (lambda v: v) if method == "latent" else shell
        if method in ("latent", "shell"):
            with torch.no_grad():
                start = decode(theta, on_shell(z))
            base = {name: w0[name] - start[name] for name in w0}
        else:
            base = {name: 0.0 for name in w0}

        def weights_of():
            decoded = decode(theta, on_shell(z))
            return {name: base[name] + decoded[name] for name in decoded}

        optimizer = torch.optim.Adam([z], lr=args.latent_lr)

    generator = torch.Generator(device=device).manual_seed(seeds[0])
    reached = torch.full((len(seeds),), -1, device=device)
    curve, curve_val, used, order = [], [], len(y_train), None
    torch.cuda.synchronize()
    began = time.time()
    for step in range(1, args.steps + 1):
        if used + BATCH > len(y_train):
            order, used = torch.rand(len(seeds), len(y_train), generator=generator, device=device).argsort(1), 0
        idx = order[:, used:used + BATCH]
        used += BATCH
        logits = forward_many(network, weights_of(), x_train[idx])
        loss = F.cross_entropy(logits.flatten(0, 1), y_train[idx].flatten(), reduction="none").view(len(seeds), -1).mean(1)
        optimizer.zero_grad(set_to_none=True)
        loss.sum().backward()
        optimizer.step()
        if method == "shell" and step <= SHELL_STEPS:
            with torch.no_grad():
                z.copy_(shell(z))
        if step % EVAL_EVERY == 0:
            with torch.no_grad():
                weights = weights_of()
                accuracy = test_accuracy(network, weights, x_test, y_test)
                curve_val.append(test_accuracy(network, weights, x_val, y_val))
            curve.append(accuracy)
            reached = torch.where((reached < 0) & (accuracy >= TARGET), step, reached)
            if step % 1000 == 0:
                print(f"  {method:8s} step {step:5d}  loss {loss.mean().item():.3f}  accuracy {accuracy.mean().item():5.2f} %  "
                      f"reached {TARGET:.0f} %: {(reached > 0).sum().item()}/{len(seeds)}")
            if not args.full and (reached > 0).all():
                break
    torch.cuda.synchronize()
    per_step = 1000 * (time.time() - began) / step
    steps = [s if s > 0 else None for s in reached.tolist()]
    done = sorted(s if s else args.steps for s in steps)
    median = (done[(len(done) - 1) // 2] + done[len(done) // 2]) / 2
    curve = torch.stack(curve).cpu()
    print(f"{method:8s} steps to {TARGET:.0f} %: median {median:.0f}, per run {steps}; "
          f"best accuracy {curve.max(0).values.mean().item():.2f} %; {per_step:.1f} ms per batch step")
    summary[method] = {"median_steps": median, "steps": steps, "ms_per_step": per_step,
                       "final_accuracy": curve[-1].tolist(), "best_accuracy": curve.max(0).values.tolist()}
    torch.save(curve, RESULTS / f"baseline_curve_{args.backbone}_{method}{suffix}.pt")
    torch.save(torch.stack(curve_val).cpu(), RESULTS / f"baseline_curve_{args.backbone}_{method}{suffix}_val.pt")

name = RESULTS / f"baseline_{args.backbone}_{'_'.join(args.methods)}{suffix}.json"
name.write_text(json.dumps({"seeds": seeds, "target": TARGET, "latent_lr": args.latent_lr, **summary}, indent=1))
print("saved:", name)

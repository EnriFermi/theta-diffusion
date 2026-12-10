"""Plan A of the post (figure "Plan A stalls"): the reverse process of the diffusion model as an optimizer on CIFAR-10.

A reverse process of K steps (deterministic DDIM steps from pure noise, benchmark.run_diffusion with
diffusion.sample); every step computes one mini-batch gradient of the task and gives it to the denoiser. The clean
estimate of a step = estimate without the gradient + w * (estimate with the gradient - estimate without it)
(diffusion.sample, guidance); w = 1 is the denoiser as trained. Seeds 1001-1010 (Theta's setting, one run per seed).
For every chain length K and every w: accuracy on the held-out training images and on the test images at the end of
the chain and the best along it, and the median steps to 55, 62, 66 %. For comparison the reference methods on the same
seeds (Adam on the weights and Theta's latent optimization) are printed from the curves of
`python src/baseline.py --first-seed 1001 --methods weights shell --full --steps 10000` (shipped in results/).

    python src/reverse_process.py --run node_26295 --guidance 1 3 6 --lengths 100 300 1000
Output: results/reverse_process_<run>.json
"""
import argparse
import json
from pathlib import Path

import torch

from benchmark import CHECK_SEEDS, cifar10_task, first_crossing, load_benchmark, median, reference_curves, run_diffusion
from diffusion import Denoiser

ROOT = Path(__file__).resolve().parents[1]
SIZES = {30: dict(width=512, depth=10, heads=8), 85: dict(width=768, depth=12, heads=12),
         300: dict(width=1024, depth=24, heads=16)}  # as in train.py

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--run", required=True, help="folder runs/<name> with checkpoint.pt")
parser.add_argument("--guidance", type=float, nargs="+", default=[1.0, 3.0, 6.0])
parser.add_argument("--lengths", type=int, nargs="+", default=[100, 300, 1000])
args = parser.parse_args()

bench = load_benchmark("theta-200M", "cuda")
state = torch.load(ROOT / "runs" / args.run / "checkpoint.pt", map_location="cuda")
denoiser = Denoiser(**SIZES[state["size"]], memory=state["args"].get("memory", False)).cuda()
denoiser.load_state_dict(state["ema"])
model = {**state["shift"], "denoiser": denoiser.eval(), "schedule": state.get("schedule"),
         "gradient_point": state["args"].get("gradient_point", "noisy")}
references = reference_curves("theta-200M")

print(f"{args.run}, training step {state['step']}, gradient point {model['gradient_point']}")
for method, name in (("weights", "Adam on the weights"), ("shell", "Theta's latent optimization")):
    at = {K: references[method]["test"][references["steps"].index(K)].mean().item() for K in args.lengths}
    print(f"{name}: " + ", ".join(f"after {K} steps {value:.1f} %" for K, value in at.items()))
print("steps | guidance | held-out images: end, best | test images: end, best | steps to 55 / 62 / 66 % (test images)")
rows = []
for K in args.lengths:
    for w in args.guidance:
        run = run_diffusion(bench, model, K, cifar10_task(bench, CHECK_SEEDS), CHECK_SEEDS, guidance=w)
        val, test = (run["curves"][part].mean(1) for part in ("val", "test"))  # [checks along the chain]
        crossing = [median(first_crossing(run["curves"]["test"], run["steps"], threshold)) for threshold in (55, 62, 66)]
        rows.append({"steps": K, "guidance": w, "val_end": val[-1].item(), "val_best": val.max().item(),
                     "test_end": test[-1].item(), "test_best": test.max().item(), "steps_to_55_62_66": crossing,
                     "eval_steps": run["steps"], "test_curve": test.tolist()})
        print(f"{K:5d} | {w:8g} | {val[-1]:5.1f}, {val.max():5.1f} | {test[-1]:5.1f}, {test.max():5.1f} | "
              + " / ".join(f"{c:g}" for c in crossing), flush=True)
json.dump({"run": args.run, "step": state["step"], "rows": rows},
          open(ROOT / "results" / f"reverse_process_{args.run}.json", "w"), indent=1)

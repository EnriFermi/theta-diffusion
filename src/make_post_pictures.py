"""Data of the pictures of the post (GPU): the two methods on real images along the runs, the first-layer filters, the
denoiser's estimate from a random network, the zoo and its tasks. src/make_post_data.py turns the file into
results/post_pictures.json and the image sheets of figures/.

What is saved in results/post_pictures.pt:
  race   CIFAR-10, seeds 4001-4050, our method (the 300M denoiser, level 0.4, Adam 0.075) and the baseline (Adam on the
         latent vectors, lr 0.05, running mean 0.98): the runs of the figure "The race to 66%", computed again.
         At the steps STEPS:
         predictions and the probability of the true class on 30 test images (the first three of every class), the
         accuracy on all test images, the first-convolution filters and biases of the first eight runs. The network shown is the
         one whose accuracy is measured: the running mean of the estimates (ours) or of the latent vectors (baseline).
         Step 0: for the baseline the initialization w0, for ours the denoiser's first estimate (no gradient yet).
  guess  what the denoiser makes of a random network: its estimate from the start at several noise levels, 30M and 300M.
  zoo    the first 64 networks of a zoo file: first-convolution filters at the start and after training, accuracy,
         classes per label.
  tasks  images: the tasks of the first eight zoo networks (CIFAR-100 classes), CIFAR-10, SVHN, the excluded copies.

The loop of our method repeats src/through_denoiser.py (rule adam); the difference between the recomputed curves and
the shipped results/*_final98_curves.pt / *_final_curves.pt is printed. Needs runs/node_26295, runs/base_16x64,
data/svhn/svhn.pt and a zoo file. About 30-40 minutes on an H100 (estimate: two 3,000-step runs on 50 networks and
two on 4).

    python src/make_post_pictures.py --zoo zoo/train
"""
import argparse
from pathlib import Path

import torch
import torchvision

from benchmark import (DUPLICATES, adam_run, anchors, cifar10_task, diffusion_gradient, initial_weights, latent_point,
                       load_benchmark, network_weights, unflatten)
from diffusion import Denoiser, adam_direction, clean_estimate, no_moments, running_mean, schedule
from tasks import DATA, MEAN, STD, forward_many

ROOT = Path(__file__).resolve().parents[1]
SIZES = {30: dict(width=512, depth=10, heads=8), 300: dict(width=1024, depth=24, heads=16)}
STEPS = list(range(0, 101, 10)) + list(range(150, 3001, 50))  # 69 steps
LEVELS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7]
FIRST = "fc.0.weight"  # the first convolution: [16, 3, 3, 3]
FIRST_BIAS = "fc.0.bias"  # its biases [16]: with them the page computes the first-layer responses to an image itself

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--zoo", required=True, help="zoo folder with shard_00000.pt")
args = parser.parse_args()

bench = load_benchmark("theta-200M", "cuda")
network = bench["network"]
x_test, y_test = bench["cifar10"]["test"]
chosen = torch.cat([(y_test == c).nonzero()[:3, 0] for c in range(10)])  # the first three test images of every class


def load_denoiser(run):
    state = torch.load(ROOT / "runs" / run / "checkpoint.pt", map_location="cuda")
    denoiser = Denoiser(**SIZES[state["size"]], memory=state["args"].get("memory", False)).cuda().eval().requires_grad_(False)
    denoiser.load_state_dict(state["ema"])
    return denoiser, state["shift"], state.get("schedule")


def estimate_at(denoiser, table, y, a, level):
    """The estimate x̂_0 = D(alpha(t) y, t) with the gradient input switched off, as in through_denoiser.py."""
    ones = torch.ones(len(y), device="cuda")
    t = level * ones
    x = schedule(t, table)[0][:, None, None] * y
    with torch.autocast("cuda", torch.bfloat16):
        out = denoiser(x, t, torch.zeros_like(x), ones, a, bench["place"], 0 * ones, torch.zeros_like(x)).float()
    return clean_estimate(out, x, t, table)


def through_run(run, seeds, on_check, level=0.4, lr=0.075, steps=3000):
    """Optimization through the denoiser (through_denoiser.py, rule adam); on_check(step, weights) at the steps STEPS."""
    denoiser, shift, table = load_denoiser(run)
    task = cifar10_task(bench, seeds)
    a, base = anchors(bench, initial_weights(seeds, "cuda"))
    y = (-shift["mean"] / shift["scale"]).expand(len(seeds), *a.shape[1:]).clone()
    moments, total = no_moments(y), torch.zeros_like(y)
    with torch.no_grad():
        on_check(0, network_weights(bench, latent_point(shift, a, estimate_at(denoiser, table, y, a, level)), base))
    for step in range(1, steps + 1):
        variable = y.requires_grad_()
        estimate = estimate_at(denoiser, table, variable, a, level)
        grad = diffusion_gradient(bench, shift, estimate.detach(), a, base, *task["batch"]())[0]
        through, = torch.autograd.grad((estimate * grad).sum(), variable)
        with torch.no_grad():
            y = y.detach() - lr / shift["scale"] * adam_direction(through, moments)
            total, result = running_mean(total, estimate.detach(), moments["count"], 0.99)
            if step in STEPS:
                on_check(step, network_weights(bench, latent_point(shift, a, result), base))


def recorder(nets):
    """The record of one method and the function that fills it."""
    memory = {"pred": torch.zeros(len(STEPS), nets, 30, dtype=torch.int8), "p_true": torch.zeros(len(STEPS), nets, 30, dtype=torch.float16),
              "accuracy": torch.zeros(len(STEPS), nets), "filters": torch.zeros(len(STEPS), 8, 16, 3, 3, 3, dtype=torch.float16),
              "bias": torch.zeros(len(STEPS), 8, 16, dtype=torch.float16)}

    @torch.no_grad()
    def record(step, weights):
        slot = STEPS.index(step)
        logits = forward_many(network, weights, x_test[chosen].expand(nets, -1, -1, -1, -1)).float()
        memory["pred"][slot] = logits.argmax(-1).cpu()
        memory["p_true"][slot] = logits.softmax(-1).gather(-1, y_test[chosen].expand(nets, -1)[..., None])[..., 0].cpu()
        memory["accuracy"][slot] = cifar10_task(bench, list(range(nets)))["accuracy"]["test"](weights).cpu()
        memory["filters"][slot] = weights[FIRST][:8].cpu()
        memory["bias"][slot] = weights[FIRST_BIAS][:8].cpu()
    return memory, record


# ---------------------------------------------------------------- the race: both methods on the 50 final seeds

seeds = list(range(4001, 4051))
ours, record = recorder(len(seeds))
through_run("node_26295", seeds, record)

bar, record = recorder(len(seeds))
calls = {"count": 0}


def judge(weights):  # adam_run calls its judges at step 0 and then every 10 steps
    step = 10 * calls["count"]
    calls["count"] += 1
    if step in STEPS:
        record(step, weights)
    return torch.zeros(len(seeds), device="cuda")


a, base = anchors(bench, initial_weights(seeds, "cuda"))
adam_run(bench, cifar10_task(bench, seeds), "sphere", 3000, {"z": a, "base": base}, stop=False, average=0.98, lr=0.05,
         judges={"dump": judge})
w0, w0_bias = (initial_weights(seeds, "cuda")[name][:8].cpu() for name in (FIRST, FIRST_BIAS))

for name, memory, saved in [("ours", ours, "through_denoiser_node_26295_level0.4_adam0.075_final_curves.pt"),
                            ("baseline", bar, "latent_adam_authors_lr0.05_final98_curves.pt")]:
    line = f"{name}: accuracy after 100 / 300 / 1,000 / 3,000 steps " + " / ".join(
        f"{memory['accuracy'][STEPS.index(s)].mean().item():.1f}" for s in (100, 300, 1000, 3000))
    path = ROOT / "results" / saved
    if path.exists():
        old = torch.load(path)
        rows = old["curves"]  # a latent_adam file holds one dict of curves per row; take the averaged row
        curves = (rows["0, average 0.98"] if "0, average 0.98" in rows else rows)["test"]
        if curves is not None:
            checks = list(old.get("checks") or [10 * i for i in range(len(curves))])
            line += "; in the saved curves " + " / ".join(f"{curves[checks.index(s)].mean().item():.1f}" for s in (100, 300, 1000, 3000))
    print(line, flush=True)

# ---------------------------------------------------------------- what the denoiser makes of a random network

guess = {}
seeds = list(range(3001, 3005))
start = initial_weights(seeds, "cuda")
flat = lambda weights: torch.cat([weights[name].flatten(1) for name in start], dim=1)
accuracy = cifar10_task(bench, seeds)["accuracy"]["test"]
for run in ("base_16x64", "node_26295"):
    denoiser, shift, table = load_denoiser(run)
    a, base = anchors(bench, start)
    y = (-shift["mean"] / shift["scale"]).expand(len(seeds), *a.shape[1:]).clone()
    row = {"filters": [], "bias": [], "accuracy": [], "change": [], "change_first": [], "cosine_with_mean": []}
    with torch.no_grad():
        for level in LEVELS:
            estimate = estimate_at(denoiser, table, y, a, level)
            weights = network_weights(bench, latent_point(shift, a, estimate), base)
            move, mean = (shift["mean"] + shift["scale"] * estimate).flatten(1), shift["mean"].expand_as(estimate).flatten(1)
            row["filters"].append(weights[FIRST].cpu())
            row["bias"].append(weights[FIRST_BIAS].cpu())
            row["accuracy"].append(accuracy(weights).cpu())
            row["change"].append(((flat(weights) - flat(start)).norm(dim=1) / flat(start).norm(dim=1)).cpu())
            row["change_first"].append(((weights[FIRST] - start[FIRST]).flatten(1).norm(dim=1) / start[FIRST].flatten(1).norm(dim=1)).cpu())
            row["cosine_with_mean"].append(torch.nn.functional.cosine_similarity(move, mean, dim=1).cpu())
        row = {name: torch.stack(values, 1) for name, values in row.items()}  # [networks, levels, ...]
        row["mean_network"] = network_weights(bench, a + shift["mean"], base)[FIRST].cpu()  # z = a + m: "the mean network of the zoo"
    final = {}

    def keep(step, weights):
        if step == 3000:
            final.update(filters=weights[FIRST].cpu(), bias=weights[FIRST_BIAS].cpu(), accuracy=accuracy(weights).cpu())
    through_run(run, seeds, keep)
    row["final_filters"], row["final_bias"], row["final_accuracy"] = final["filters"], final["bias"], final["accuracy"]
    guess[run] = row
    print(f"{run}: accuracy of the estimate from the start, by level {LEVELS}: " + " / ".join(f"{v:.1f}" for v in row["accuracy"].mean(0).tolist())
          + f"; after 3,000 steps {row['final_accuracy'].mean().item():.1f}; change of the first convolution at 0.4: "
          f"{row['change_first'][:, LEVELS.index(0.4)].mean().item():.2f}", flush=True)
guess["start_filters"], guess["start_bias"] = start[FIRST].cpu(), start[FIRST_BIAS].cpu()

# ---------------------------------------------------------------- the zoo and the images of the tasks

shard = torch.load(Path(args.zoo) / "shard_00000.pt", map_location="cuda")
count = 64
base = unflatten(bench["theta"], shard["base"][:count].float())
with torch.no_grad():
    begin = network_weights(bench, shard["z_start"][:count].float(), base)[FIRST]
    trained = network_weights(bench, shard["z"][:count].float(), base)[FIRST]
zoo = {"start": begin.cpu(), "trained": trained.cpu(), "accuracy": shard["accuracy"][:count].cpu(), "k": shard["k"][:count].cpu(),
       "change": ((trained - begin).flatten(1).norm(dim=1) / begin.flatten(1).norm(dim=1)).cpu()}
print(f"zoo: mean relative change of the first convolution over 64 networks {zoo['change'].mean().item():.2f}; "
      f"the baseline on CIFAR-10 after 3,000 steps {((bar['filters'][-1].float() - w0).flatten(1).norm(dim=1) / w0.flatten(1).norm(dim=1)).mean().item():.2f}, "
      f"ours {((ours['filters'][-1].float() - w0).flatten(1).norm(dim=1) / w0.flatten(1).norm(dim=1)).mean().item():.2f}", flush=True)

cifar100 = torchvision.datasets.CIFAR100(DATA, train=True)
cifar100_test = torchvision.datasets.CIFAR100(DATA, train=False)
cifar10 = torchvision.datasets.CIFAR10(DATA, train=False)
cifar10_train = torchvision.datasets.CIFAR10(DATA, train=True)
duplicates = torch.load(DUPLICATES)
excluded, labels100 = set(duplicates["train"]), torch.as_tensor(cifar100.targets)
class_images = []
for c in range(100):
    index = [i for i in (labels100 == c).nonzero()[:, 0].tolist() if i not in excluded][:2]
    class_images.append(torch.as_tensor(cifar100.data[index]))
labels10 = torch.as_tensor(cifar10.targets)
svhn = torch.load(DATA.parent / "svhn" / "svhn.pt")
svhn_images, svhn_labels = svhn["test"]
pairs = []
for split10, i10, split100, i100, distance in duplicates["pairs"]:  # (CIFAR-10 split, index, CIFAR-100 split, index, distance)
    pairs.append({"cifar10": torch.as_tensor((cifar10_train if split10 == "train" else cifar10).data[i10]),
                  "cifar100": torch.as_tensor((cifar100 if split100 == "train" else cifar100_test).data[i100]), "distance": distance})
tasks = {
    "groups": shard["groups"][:8].cpu(), "k": shard["k"][:8].cpu(), "accuracy": shard["accuracy"][:8].cpu(),
    "cifar100_names": cifar100.classes, "cifar100_images": torch.stack(class_images),  # [100, 2, 32, 32, 3], uint8
    "cifar10_names": cifar10.classes, "cifar10_images": torch.as_tensor(cifar10.data)[[int((labels10 == c).nonzero()[0]) for c in range(10)]],
    "svhn_images": torch.stack([svhn_images[int((svhn_labels == c).nonzero()[0])] for c in range(10)]),  # as stored in svhn.pt
    "pairs": pairs,
}

torch.save({
    "steps": STEPS, "levels": LEVELS,
    "race": {"seeds": list(range(4001, 4051)), "ours": ours, "bar": bar, "start_filters": w0, "start_bias": w0_bias,
             "normalization": {"mean": list(MEAN), "std": list(STD)},  # the network sees (image / 255 - mean) / std
             "images": torch.as_tensor(cifar10.data)[chosen.cpu()], "labels": y_test[chosen].cpu(), "image_index": chosen.cpu()},
    "guess": guess, "zoo": zoo, "tasks": tasks,
}, ROOT / "results" / "post_pictures.pt")
print("written: results/post_pictures.pt", flush=True)

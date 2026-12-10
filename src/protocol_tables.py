"""Tables of docs/NUMBERS.md counted from the shipped curve files: the final protocol on fresh seeds, the controls on
the reporting runs, the fixed-budget comparison and the pretrained start. Runs on a CPU in about half a minute.

Fresh seeds. The checkpoints, step rules, settings and thresholds were fixed before these runs, on seeds never used
before: CIFAR-10 7001-7050, tasks from held-out CIFAR-100 classes 8001-8032, SVHN 9001-9032 (the SVHN runs are those of
the main result). 3,000 steps per run. The rule written down before the runs: the baseline (Theta's latent
optimization with its tuned step) is run with two averagings of the latents, 0.98 and 0.99, and at every threshold
the better of the two (fewer median steps) goes into the ratio. The table says which one it took.

Counting as in make_post_data.py: steps to a threshold are the first check at or above it on the test images, per
run; the median counts a run that never gets there as infinity; ratio = baseline median / our median; in brackets the
95 % bootstrap interval of the ratio (benchmark.ratio_interval: the same runs resampled for both methods), "-" where a
median can be infinite.

Controls on the reporting runs (CIFAR-10, seeds 4001-4050, 3,000 steps): steps to 66 % on the test images, in brackets
the 95 % interval of the median over 10,000 resamples of the runs (generator seed 0; the lower middle value of each
resample), and the share of the gain: (baseline - row) / (baseline - full method with the 300M denoiser).

Fixed budget (CIFAR-10, exploration seeds 3001-3016): both methods decay their step by a cosine to zero over T steps;
mean test accuracy at the end of the run, for every step size; for the baseline the better of its two rows (no
averaging, averaging 0.98).

The same budgets once on the reporting runs (seeds 4001-4050, the best step of each method above, files *_budget):
mean and standard error over the 50 runs of the test accuracy at the end of the run.

Pretrained start: steps to 66 % on the test images, median (runs reaching it) of every cell of
results/pretrained_finetune.json (src/pretrained_finetune.py).

Denoiser taken out after step K (through_denoiser.py --off-at): stage A, the hand-over tuned on the exploration runs
(seeds 3001-3016; the chosen setting has the smallest sum of the median steps to 66 % on the test images at K = 100
and K = 400, a median that is not reached counted as 3,000); stage B, the chosen setting once on the reporting runs (seeds 4001-4050):
median accuracy over the runs at steps 300 / 1,000 / 2,000, steps to 66 % with the interval of the median, how many
runs reach 66 % later than the same run of the full method, and the share of the gain lost,
(row - full method) / (baseline - full method).

Four more tasks (--other; seeds 9001-9032, 3,000 steps): thresholds are the baseline's mean test accuracy after 300,
1,000 and 3,000 steps rounded down (the middle one is the main threshold); at every threshold the better of the
baseline rows with averaging 0.98 and without averaging goes into the ratio; "earlier" counts the runs that reach the
threshold before the same run of the baseline.

ViT-Tiny on CIFAR-10 (src/transfer_probe.py --net vit, the best step of each method, seeds 3001-3004 from the two
folders results/transfer_vit/seeds_*): test accuracy at step 1,000, mean and standard error over the runs, and the
paired difference "through the denoiser - latent optimization".

    python src/protocol_tables.py
"""
import argparse
import json
import math
from pathlib import Path

import torch

argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()  # no options
from benchmark import first_crossing, median, ratio_interval  # the same counting as in the experiments

ROOT = Path(__file__).resolve().parents[1]
STEPS = 3000
TASKS = {  # baseline file, suffix of our files, thresholds written down before the runs
    "CIFAR-10, seeds 7001-7050": ("latent_adam_authors_lr0.05_final7", "final7", [50, 55, 60, 63, 66, 67, 68]),
    "held-out CIFAR-100 classes, seeds 8001-8032": ("latent_adam_authors_heldout_lr0.05_final8", "heldout_final8",
                                                    [50, 55, 60, 63]),
    # SVHN: the accuracy of the baseline after 300, 1,000 and 3,000 steps, rounded down; 20 % is the share of the most
    # frequent digit and says nothing
    "SVHN, seeds 9001-9032": ("latent_adam_authors_svhn_lr0.02_final", "svhn_final", [20, 64, 66, 83]),
}
OURS = {"300M, Adam 0.075": "node_26295_level0.4_adam0.075", "300M, chunks 0.018": "node_26295_level0.4_chunks0.018",
        "fine-tuned 300M, Adam 0.075": "ft_early_300_level0.4_adam0.075",
        "fine-tuned 300M, chunks 0.018": "ft_early_300_level0.4_chunks0.018",
        "30M, Adam 0.075": "base_16x64_level0.4_adam0.075", "30M, chunks 0.018": "base_16x64_level0.4_chunks0.018"}


def test_curve(name, row=None):
    """Test accuracy [checks, runs] up to STEPS and the steps of the checks."""
    saved = torch.load(ROOT / "results" / f"{name}_curves.pt")
    curves = saved["curves"][row] if row else saved["curves"]
    checks = saved.get("checks") or [10 * i for i in range(len(curves["test"]))]
    keep = [i for i, step in enumerate(checks) if step <= STEPS]
    return curves["test"].float()[keep], [checks[i] for i in keep]


def cell(steps):
    value = median(steps)
    return f"{value:.0f}" if value < math.inf else "not reached", sum(s < math.inf for s in steps)


for task, (bar_file, suffix, thresholds) in TASKS.items():
    bars = {average: test_curve(bar_file, f"0, average {average}") for average in ("0.98", "0.99")}
    print(f"\nFresh seeds, {task}; steps to the threshold on test images: median (runs reaching it), ratio [95 % interval]")
    for threshold in thresholds:
        candidates = {average: first_crossing(*bars[average], threshold) for average in bars}
        better = "0.99" if median(candidates["0.99"]) < median(candidates["0.98"]) else "0.98"
        bar = candidates[better]
        print(f"  {threshold}%: baseline, averaging 0.98: {'%s (%d)' % cell(candidates['0.98'])}, "
              f"averaging 0.99: {'%s (%d)' % cell(candidates['0.99'])} -> ratios against averaging {better}")
        for label, name in OURS.items():
            ours = first_crossing(*test_curve(f"through_denoiser_{name}_{suffix}"), threshold)
            value, reached = cell(ours)
            ratio = median(bar) / median(ours) if math.isfinite(median(bar)) and math.isfinite(median(ours)) else None
            interval = ratio_interval(bar, ours)
            print(f"      {label:30s} {value:>11s} ({reached:2d})  "
                  + (f"{ratio:.2f} " if ratio else "-    ")
                  + (f"[{interval[0]:.2f}; {interval[1]:.2f}]" if interval else "-"))


print("\nControls on the reporting runs, CIFAR-10, seeds 4001-4050; steps to 66 % on test images: median [95 % interval]"
      " (runs reaching it), share of the gain")


def median_interval(steps, draws=10000):
    """95 % interval of the median over resampled runs (lower middle value: finite whenever the median is)."""
    steps = torch.tensor(steps, dtype=torch.float64)
    pick = torch.randint(len(steps), (draws, len(steps)), generator=torch.Generator().manual_seed(0))
    medians = steps[pick].median(1).values
    return medians.quantile(0.025).item(), medians.quantile(0.975).item()


CONTROLS = {"tuned baseline, lr 0.05, averaging 0.98": ("latent_adam_authors_lr0.05_final98", "0, average 0.98"),
            "300M, full method": ("through_denoiser_node_26295_level0.4_adam0.075_final", None),
            "300M, labels rolled by 3": ("through_denoiser_node_26295_level0.4_adam0.075_permuted_final", None),
            "300M, Jacobian frozen at the start": ("through_denoiser_node_26295_level0.4_adam0.075_frozen_final", None),
            "300M, no gradient path": ("through_denoiser_node_26295_level0.4_adam0.075_straight_final", None),
            "300M, head start only, Adam 0.05": ("through_denoiser_node_26295_level0.4_adam0.05_start_final", None),
            "300M, head start only, Adam 0.075": ("through_denoiser_node_26295_level0.4_adam0.075_start_final", None),
            "30M, full method": ("through_denoiser_base_16x64_level0.4_adam0.075_final", None),
            "30M, Jacobian frozen at the start": ("through_denoiser_base_16x64_level0.4_adam0.075_frozen_final", None),
            "30M, no gradient path": ("through_denoiser_base_16x64_level0.4_adam0.075_straight_final", None),
            "30M, head start only, Adam 0.05": ("through_denoiser_base_16x64_level0.4_adam0.05_start_final", None)}
crossings = {label: first_crossing(*test_curve(name, row), 66) for label, (name, row) in CONTROLS.items()}
bar, full = median(crossings["tuned baseline, lr 0.05, averaging 0.98"]), median(crossings["300M, full method"])
for label, steps in crossings.items():
    value, reached = cell(steps)
    low, high = median_interval(steps)
    share = (bar - median(steps)) / (bar - full) if math.isfinite(median(steps)) else None
    high = f"{high:.0f}" if math.isfinite(high) else "-"
    print(f"  {label:40s} {value:>11s} [{low:.0f}; {high}] ({reached:2d})  "
          + (f"{share:+.2f}" if share is not None else "-"))

print("\nFixed budget, CIFAR-10, seeds 3001-3016: mean test accuracy (%) at the end of runs of T steps with a cosine decay")
BUDGETS = [600, 900, 1200, 1500, 1800, 2400, 3000]
for method, steps in (("baseline", [0.02, 0.03, 0.05, 0.08, 0.12]), ("ours, 300M", [0.035, 0.05, 0.075, 0.11, 0.16])):
    print(f"  {method}: step " + " / ".join(f"{lr:g}" for lr in steps))
    for T in BUDGETS:
        cells = []
        for lr in steps:
            name = (f"latent_adam_authors_lr{lr}_decay{T}" if method == "baseline"
                    else f"through_denoiser_node_26295_level0.4_adam{lr:g}_decay{T}")
            path = ROOT / "results" / f"{name}_curves.pt"
            if not path.exists():
                cells.append("    -")
                continue
            curves = torch.load(path)["curves"]
            rows = [curves[row] for row in ("0", "0, average 0.98")] if method == "baseline" else [curves]
            cells.append(f"{max(row['test'][-1].float().mean().item() for row in rows):5.1f}")
        if any(c.strip() != "-" for c in cells):  # not every method was run at every budget
            print(f"    T = {T:4d}: " + " ".join(cells))

print("\nPretrained start, CIFAR-10, seeds 3001-3016: steps to 66 % on test images, median (runs reaching it); "
      "accuracy after 300 steps")
for key, row in json.loads((ROOT / "results" / "pretrained_finetune.json").read_text()).items():
    if isinstance(row, dict) and "test_median" in row:
        value = f"{row['test_median']:.0f}" if math.isfinite(row["test_median"]) else "not reached"
        print(f"  {key:22s} {value:>11s} ({row['test_reached']:2d})  {row['accuracy'][0]:.1f} %")


print("\nFixed budget on the reporting runs, CIFAR-10, seeds 4001-4050: test accuracy (%) at the end of the run, "
      "mean +- standard error")
for T in BUDGETS:
    cells = []
    for name, rows in ((f"latent_adam_authors_lr0.05_decay{T}_budget", ("0", "0, average 0.98")),
                       (f"through_denoiser_node_26295_level0.4_adam0.075_decay{T}_budget", (None,))):
        path = ROOT / "results" / f"{name}_curves.pt"
        if not path.exists():
            cells.append(f"{'-':>12s}")
            continue
        curves = torch.load(path)["curves"]
        end = max(((curves[row] if row else curves)["test"][-1].float() for row in rows), key=lambda e: e.mean().item())
        cells.append(f"{end.mean().item():5.1f} +- {(end.std() / len(end) ** 0.5).item():.1f}")
    print(f"  T = {T:4d}: baseline (lr 0.05) {cells[0]}   ours (300M, Adam 0.075) {cells[1]}")

print("\nDenoiser taken out after step K, stage A: hand-over tuned on seeds 3001-3016 (300M, Adam 0.075 before it); "
      "steps to 66 % on test images, median (runs reaching it)")
TUNE = [(0, lr) for lr in (0.0125, 0.02, 0.03, 0.05)] + [(100, lr) for lr in (0.0125, 0.02, 0.03, 0.05, 0.075, 0.11)] + [
    (300, lr) for lr in (0.05, 0.075, 0.11)]
for warmup, lr in TUNE:
    cells, total = [], 0
    for K in (100, 400):
        steps = first_crossing(*test_curve(f"through_denoiser_node_26295_level0.4_adam0.075_off{K}_lr{lr:g}"
                                           + (f"_warm{warmup}" if warmup else "") + "_tune"), 66)
        total += min(median(steps), STEPS)
        cells.append("%s (%d)" % cell(steps))
    print(f"  warm-up {warmup:3d}, step after it {lr:<6g}  K = 100: {cells[0]:>11s}  K = 400: {cells[1]:>11s}  sum {total:5.0f}")

print("\nDenoiser taken out after step K, stage B: warm-up 100, Adam 0.075 after the hand-over, seeds 4001-4050; median "
      "test accuracy at 300 / 1,000 / 2,000; steps to 66 %: median [95 % interval] (runs reaching it); runs later than "
      "the full method; share of the gain lost")
full_steps = crossings["300M, full method"]
OFF = {f"taken out after step {K}": (f"through_denoiser_node_26295_level0.4_adam0.075_off{K}_lr0.075_warm100_final", None)
       for K in (50, 100, 200, 400, 800)}
OFF["not taken out (full method)"] = CONTROLS["300M, full method"]
OFF["tuned baseline"] = CONTROLS["tuned baseline, lr 0.05, averaging 0.98"]
for label, (name, row) in OFF.items():
    curve, checks = test_curve(name, row)
    steps = first_crossing(curve, checks, 66)
    value, reached = cell(steps)
    low, high = median_interval(steps)
    at = " / ".join(f"{curve[checks.index(mark)].median().item():.1f}" for mark in (300, 1000, 2000))
    later = sum(s > f for s, f in zip(steps, full_steps))
    lost = (median(steps) - full) / (bar - full)
    print(f"  {label:30s} {at}   {value:>5s} [{low:.0f}; {high:.0f}] ({reached:2d})   later: {later:2d} of {len(steps)}   "
          f"lost: {100 * lost:3.0f} %")

print("\nFour more tasks, seeds 9001-9032: steps to the threshold on test images, median (runs reaching it), ratio "
      "[95 % interval], runs earlier than the baseline; test accuracy after 300 / 1,000 / 3,000 steps")
for data, lr in (("eurosat", 0.03), ("kmnist", 0.03), ("fashion_mnist", 0.03), ("mnist", 0.02)):
    averaged, plain = (test_curve(f"latent_adam_authors_{data}_lr{lr}_final", row) for row in ("0, average 0.98", "0"))
    curve, checks = averaged
    thresholds = [math.floor(curve[checks.index(mark)].mean().item()) for mark in (300, 1000, 3000)]
    print(f"  {data}: baseline lr {lr}, averaging 0.98: accuracy " + " / ".join(
        f"{curve[checks.index(mark)].mean().item():.1f}" for mark in (300, 1000, 3000))
          + f"; thresholds {' / '.join(map(str, thresholds))} %, main {thresholds[1]} %")
    for label, name in OURS.items():
        ours_curve, ours_checks = test_curve(f"through_denoiser_{name}_{data}_final")
        cells = []
        for threshold in thresholds:
            ours = first_crossing(ours_curve, ours_checks, threshold)
            bar_steps = min((first_crossing(*rows, threshold) for rows in (averaged, plain)), key=median)
            interval = ratio_interval(bar_steps, ours)
            cells.append(f"{threshold}%: {'%s (%d)' % cell(ours)} vs {'%s (%d)' % cell(bar_steps)} "
                         f"{median(bar_steps) / median(ours):.2f} [{interval[0]:.2f}; {interval[1]:.2f}] "
                         f"earlier {sum(o < b for o, b in zip(ours, bar_steps))}")
        at = " / ".join(f"{ours_curve[ours_checks.index(mark)].mean().item():.1f}" for mark in (300, 1000, 3000))
        print(f"    {label:30s} " + " | ".join(cells) + f" | {at}")

print("\nViT-Tiny on CIFAR-10, seeds 3001-3004: test accuracy (%) at step 1,000, mean +- standard error (single runs); "
      "mean at step 300")
VIT = {"Adam on the weights, 0.0003": "transfer_probe_vit192x12_weights0.0003_mean0",
       "latent optimization, 0.01": "transfer_probe_vit192x12_latent0.01_mean0.98",
       "through the denoiser, 0.03": "transfer_probe_vit192x12_through0.03_mean0.99_node_26295_level0.4_start"}
at_1000 = {}
for label, name in VIT.items():
    saved = [torch.load(ROOT / "results" / "transfer_vit" / folder / f"{name}.pt")
             for folder in ("seeds_3001_3002", "seeds_3003_3004")]
    at = {mark: torch.cat([100 * f["accuracy"][f["checks"].index(mark)].float() for f in saved]) for mark in (300, 1000)}
    at_1000[label] = v = at[1000]
    print(f"  {label:30s} {v.mean().item():.1f} +- {(v.std() / len(v) ** 0.5).item():.1f}  ("
          + " / ".join(f"{x:.1f}" for x in v.tolist()) + f"); step 300: {at[300].mean().item():.1f}")
difference = at_1000["through the denoiser, 0.03"] - at_1000["latent optimization, 0.01"]
print(f"  through the denoiser - latent optimization, paired: {difference.mean().item():+.2f} +- "
      f"{(difference.std() / len(difference) ** 0.5).item():.2f} points")

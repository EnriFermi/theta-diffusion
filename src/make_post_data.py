"""All numbers of the post's figures and data tables, from the saved accuracy curves of every run: the main result
("The race to 66%", "Move the finish line", section 4), the fresh seeds, the four more tasks, the fixed budget, the
controls of "Take it apart", the denoiser taken out after step K, the pretrained start.

Reads results/*_curves.pt (one curve per run, a check every 10 steps; the four more tasks in
results/other_tasks_final/, the denoiser taken out after step K in results/off_at/, one file per K), written by
latent_adam.py (the baseline) and through_denoiser.py (our method), and results/pretrained_finetune.json; writes
results/post_data.json and prints the tables. The repository ships these files, so this program runs on a CPU (about
30 seconds); rerun the commands of docs/REPRODUCE.md to recompute them.

A latent_adam file holds several rows named after their averaging ("0" - none, "0, average 0.98" - a running mean
0.98 of the latents); a through_denoiser file holds a single row. Steps to a target: the first check at or above it,
per run; the median over runs is the mean of the two middle values, with a run that never gets there counted as
infinity. Ratios against the baseline are ratios of medians; "earlier_by" is the mean paired difference in steps over
the seeds on which both methods reach the target, with its standard error; "ratio_interval" is a 95 % bootstrap
interval of the ratio over the runs of one task.

If results/post_pictures.pt exists (src/make_post_pictures.py writes it on a GPU), it also writes
results/post_pictures.json and the image sheets of figures/: predictions on real images along the runs, first-layer
filters, the denoiser's estimate from a random network, the zoo and its tasks.

    python src/make_post_data.py
"""
import argparse
import base64
import json
import math
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()  # no options
from benchmark import first_crossing, median, ratio_interval  # the same counting as in the experiments

AVERAGED = "0, average 0.98"
METHODS = {  # id: label, group, curve file per task (name[:row])
    # the short names are for the readout panels of the figures
    "bar": ("Tuned latent Adam", "baseline", {
        "cifar10": f"latent_adam_authors_lr0.05_final98:{AVERAGED}",
        "heldout": f"latent_adam_authors_heldout_lr0.05_final98:{AVERAGED}",
        "svhn": f"latent_adam_authors_svhn_lr0.02_final:{AVERAGED}"}),
    "bar_plain": ("Tuned latent Adam, no averaging", "baseline", {
        "cifar10": "latent_adam_authors_lr0.05_final98:0",
        "heldout": "latent_adam_authors_heldout_lr0.05_final98:0",
        "svhn": "latent_adam_authors_svhn_lr0.02_final:0"}),
    "ours_300_adam": ("Through the denoiser, 300M", "ours", {
        "cifar10": "through_denoiser_node_26295_level0.4_adam0.075_final",
        "heldout": "through_denoiser_node_26295_level0.4_adam0.075_heldout_final",
        "svhn": "through_denoiser_node_26295_level0.4_adam0.075_svhn_final"}),
    "ours_300_plain": ("Through the denoiser, 300M, fixed-length step", "ours", {
        "cifar10": "through_denoiser_node_26295_level0.4_chunks0.018_final",
        "heldout": "through_denoiser_node_26295_level0.4_chunks0.018_heldout_final",
        "svhn": "through_denoiser_node_26295_level0.4_chunks0.018_svhn_final"}),
    "ours_30_adam": ("Through the denoiser, 30M", "ours", {
        "cifar10": "through_denoiser_base_16x64_level0.4_adam0.075_final",
        "heldout": "through_denoiser_base_16x64_level0.4_adam0.075_heldout_final",
        "svhn": "through_denoiser_base_16x64_level0.4_adam0.075_svhn_final"}),
    "ours_30_plain": ("Through the denoiser, 30M, fixed-length step", "ours", {
        "cifar10": "through_denoiser_base_16x64_level0.4_chunks0.018_final",
        "heldout": "through_denoiser_base_16x64_level0.4_chunks0.018_heldout_final",
        "svhn": "through_denoiser_base_16x64_level0.4_chunks0.018_svhn_final"}),
}
TASKS = {  # thresholds of SVHN: the accuracy of the tuned baseline after 300, 1 000 and 3 000 steps, rounded down
    "cifar10": {"label": "CIFAR-10", "thresholds": [50, 55, 60, 63, 66, 67, 68], "main": 66,
                "parts": {"test": "test images", "val": "validation images (training images never trained on)"}},
    "heldout": {"label": "Tasks from held-out CIFAR-100 classes", "thresholds": [50, 55, 60, 63, 66], "main": 60,
                "parts": {"test": "test images of the task's classes"}},
    "svhn": {"label": "SVHN", "thresholds": [20, 64, 66, 83], "main": 66,
             "parts": {"test": "test images", "val": "validation images (training images never trained on)"}},
}
# Fresh runs: the order of the final measurement was written down before they ran; these
# seeds were used for nothing before. The same methods, plus the one fine-tuned checkpoint (section 7 of the post).
# SVHN keeps its seeds 9001–9032 (it took part in no choice); only the fine-tuned row is new there.
FRESH_SUFFIX = {"cifar10": ("_final", "_final7"), "heldout": ("_heldout_final", "_heldout_final8"), "svhn": ("", "")}
FRESH_BAR = {"cifar10": "latent_adam_authors_lr0.05_final7", "heldout": "latent_adam_authors_heldout_lr0.05_final8",
             "svhn": "latent_adam_authors_svhn_lr0.02_final"}
FINETUNED = ("Through the fine-tuned 300M denoiser", "ours", {
    "cifar10": "through_denoiser_ft_early_300_level0.4_adam0.075_final7",
    "heldout": "through_denoiser_ft_early_300_level0.4_adam0.075_heldout_final8",
    "svhn": "through_denoiser_ft_early_300_level0.4_adam0.075_svhn_final"})


def fresh_methods():
    """The methods of the post on the fresh runs, and the fine-tuned checkpoint."""
    out = {}
    for name, (label, group, files) in METHODS.items():
        new = {}
        for task, source in files.items():
            if name.startswith("bar"):
                new[task] = FRESH_BAR[task] + ":" + source.partition(":")[2]
            else:
                old, fresh = FRESH_SUFFIX[task]
                new[task] = source[: len(source) - len(old)] + fresh if old else source
        out[name] = (label, group, new)
    out["ours_300_ft"] = FINETUNED
    # the protocol of the fresh runs: the baseline is run with averaging 0.98 and 0.99, and the
    # better of the two goes into every ratio, target by target (task_data does the choice)
    out["bar_99"] = ("Tuned latent Adam, averaging 0.99", "baseline",
                     {task: FRESH_BAR[task] + ":0, average 0.99" for task in ("cifar10", "heldout")})
    return out


MARKS = [100, 300, 1000, 2000, 3000]
RUN_CURVES = ("bar", "ours_300_adam")  # methods whose single runs are drawn
STEPS = 3000  # every method ran at least this long; the article compares within it


def load(source):
    """Curves of one row: {"test": [checks, runs], "val": ...}, the steps of the checks and the seeds."""
    name, _, row = source.partition(":")
    saved = torch.load(ROOT / "results" / f"{name}_curves.pt")
    curves = saved["curves"][row] if row else saved["curves"]
    if not row and "test" not in curves and len(curves) == 1:  # a file with a single named row
        curves = next(iter(curves.values()))
    checks = saved.get("checks") or [10 * i for i in range(len(curves["test"]))]
    keep = [i for i, step in enumerate(checks) if step <= STEPS]
    return {part: curve.float()[keep] for part, curve in curves.items()}, [checks[i] for i in keep], saved["seeds"]


def steps_cell(steps):
    reached = sum(s < math.inf for s in steps)
    value = median(steps)
    finite = [s for s in steps if s < math.inf]
    return {"median": value if value < math.inf else None, "reached": reached, "runs": len(steps),
            "fastest": min(finite, default=None), "slowest": max(finite) if reached == len(steps) else None}


def median_noise(run_steps, size=16, draws=10000):
    """Standard deviation of the median of `size` runs drawn without replacement from the final runs, with the
    counting of the experiments (mean of the two middle values; a run that never gets there is infinity). It estimates
    how much a median of 16 runs moves from the choice of runs alone: initializations and batch orders of one task."""
    steps = [s if s is not None else math.inf for s in run_steps]
    g = torch.Generator().manual_seed(1)
    medians = torch.tensor([median([steps[i] for i in torch.randperm(len(steps), generator=g)[:size].tolist()]) for _ in range(draws)])
    finite = medians[medians.isfinite()]
    return {"sd": round(finite.std().item()), "interval_95": [round(finite.quantile(0.025).item()), round(finite.quantile(0.975).item())],
            "runs": len(steps), "size": size, "draws": draws, "infinite_draws": int((~medians.isfinite()).sum())}


SHORT = {"bar": "Tuned latent Adam", "bar_plain": "Tuned latent Adam, no averaging",
         "ours_300_adam": "Through the denoiser, 300M", "ours_300_plain": "300M, fixed-length step",
         "ours_30_adam": "Through the denoiser, 30M", "ours_30_plain": "30M, fixed-length step",
         "ours_300_ft": "Fine-tuned 300M"}
results = {"updated": "2026-12-10", "marks": MARKS, "steps_run": STEPS, "tasks": {},
           "methods": {name: {"label": label, "short": SHORT[name], "group": group}
                       for name, (label, group, _) in {**METHODS, "ours_300_ft": FINETUNED}.items()}}
def task_data(task, spec, methods, run_curves):
    """Everything the figures need about one task on one set of runs: curves, steps to every target, ratios.
    If the methods hold a second baseline row "bar_99" for this task, the row "bar" becomes, target by target, the
    better of the two (fewer median steps), and out["bar_choice"] says which averaging it is."""
    methods = {name: m for name, m in methods.items() if task in m[2]}
    out = {"label": spec["label"], "thresholds": spec["thresholds"], "main": spec["main"], "parts": spec["parts"],
           "series": [], "rows": {}}
    crossings, start = {}, None
    for name, (_, _, files) in methods.items():
        curves, checks, seeds = load(files[task])
        out.setdefault("seeds", f"{seeds[0]}–{seeds[-1]}")
        out.setdefault("runs", len(seeds))
        assert out["runs"] == len(seeds) and out["seeds"] == f"{seeds[0]}–{seeds[-1]}", f"{task}, {name}: other seeds"
        # Step 0 is the shared random initialization: every method starts run i from the same network. The baseline
        # files hold its accuracy; the files of our method begin at the first check (step 10), so it is put in front.
        if checks[0] == 0:
            start = start or {part: curve[0] for part, curve in curves.items()}
        else:
            curves, checks = {part: torch.cat([start[part][None], curve]) for part, curve in curves.items()}, [0] + checks
        test = curves["test"]
        mean, error = test.mean(1), test.std(1) / len(seeds) ** 0.5
        # the median over runs at every check: the thick lines of Figure 1, so that they cross a target close to the
        # median step of first crossing marked on it
        out["series"].append({"id": name, "steps": checks, "mean": [round(v, 2) for v in mean.tolist()],
                              "median": [round(v, 2) for v in test.quantile(0.5, dim=1).tolist()],
                              "lo": [round(v, 2) for v in (mean - 2 * error).tolist()],
                              "hi": [round(v, 2) for v in (mean + 2 * error).tolist()]})
        crossings[name] = {part: {th: first_crossing(curves[part], checks, th) for th in spec["thresholds"]}
                           for part in spec["parts"]}
        out["rows"][name] = {
            "steps": {part: {str(th): steps_cell(crossings[name][part][th]) for th in spec["thresholds"]}
                      for part in spec["parts"]},
            "accuracy": {str(mark): round(test[checks.index(mark)].mean().item(), 1) for mark in MARKS},
            "accuracy_spread": {str(mark): round(test[checks.index(mark)].std().item(), 1) for mark in MARKS},
            # every run on its own: the step of its first check at or above the main target (null: never within the run)
            "run_steps": [s if s < math.inf else None for s in crossings[name]["test"][spec["main"]]]}
        if name in run_curves:  # test accuracy of every run, a point every 30 steps: [runs][points]
            out.setdefault("run_curves", {"steps": checks[::3]})[name] = [[round(v, 1) for v in run]
                                                                          for run in test[::3].T.tolist()]
    second = spec.get("second", "bar_99")
    if second in out["rows"]:  # the better of the two baseline rows at every target
        out["bar_choice"] = {}
        for part in spec["parts"]:
            out["bar_choice"][part] = {}
            for th in spec["thresholds"]:
                a, b = out["rows"]["bar"]["steps"][part][str(th)], out["rows"][second]["steps"][part][str(th)]
                better = b["median"] is not None and (a["median"] is None or b["median"] < a["median"])
                out["bar_choice"][part][str(th)] = second if better else "bar"
                if better:
                    out["rows"]["bar"]["steps"][part][str(th)] = b
                    crossings["bar"][part][th] = crossings[second][part][th]
    for name, row in out["rows"].items():  # against the tuned baseline: ratio of medians, paired difference in steps
        row["against_bar"] = {}
        for part in spec["parts"]:
            row["against_bar"][part] = {}
            for th in spec["thresholds"]:
                ours, bar = row["steps"][part][str(th)], out["rows"]["bar"]["steps"][part][str(th)]
                gain = torch.tensor([float(b - s) for b, s in zip(crossings["bar"][part][th], crossings[name][part][th])
                                     if b < math.inf and s < math.inf])
                row["against_bar"][part][str(th)] = {
                    "ratio": round(bar["median"] / ours["median"], 2) if bar["median"] and ours["median"] else None,
                    "ratio_interval": ratio_interval(crossings["bar"][part][th], crossings[name][part][th]),
                    "earlier_by": round(gain.mean().item()) if len(gain) > 1 else None,
                    "earlier_by_se": round((gain.std() / len(gain) ** 0.5).item()) if len(gain) > 1 else None,
                    "pairs": len(gain),
                    # pairs share the initialization and the batches; a run that never gets there counts as infinity
                    "first_in": sum(s < b for b, s in zip(crossings["bar"][part][th], crossings[name][part][th])),
                    "runs": len(crossings[name][part][th])}
    if task == "cifar10":  # noise of a median of 16 runs, for the controls of Figure 7 (16 exploration runs each)
        out["median16_noise"] = {name: median_noise(out["rows"][name]["run_steps"]) for name in ("ours_300_adam", "bar")}
    print(f"{spec['label']}, seeds {out['seeds']}, {out['runs']} runs; steps to {spec['main']}% on test images, "
          f"median (runs reaching it), ratio to the tuned baseline; accuracy after {' / '.join(map(str, MARKS))} steps")
    for name, row in out["rows"].items():
        cell = row["steps"]["test"][str(spec["main"])]
        print(f"  {name:15s} {cell['median'] or float('nan'):6.0f} ({cell['reached']:2d})  "
              f"x{row['against_bar']['test'][str(spec['main'])]['ratio'] or float('nan'):.2f}   "
              + " / ".join(f"{row['accuracy'][str(mark)]:.1f}" for mark in MARKS))
    return out


for task, spec in TASKS.items():
    results["tasks"][task] = task_data(task, spec, METHODS, RUN_CURVES)
# The targets the protocol of the fresh runs wrote down. Figure 1 shows the held-out classes on the
# fresh runs at 60%, the main target of these tasks throughout the post, written down for the fresh runs before they ran.
FRESH_THRESHOLDS = {"heldout": [50, 55, 60, 63]}
FRESH_MAIN = {"heldout": 60}
results["fresh"] = {task: task_data(task, {**spec, "thresholds": FRESH_THRESHOLDS.get(task, spec["thresholds"]),
                                           "main": FRESH_MAIN.get(task, spec["main"])},
                                    fresh_methods(), ("bar", "bar_99", "ours_300_adam") if task == "heldout" else ())
                    for task, spec in TASKS.items()}
for task, out in results["fresh"].items():  # only the held-out classes are drawn from the fresh runs
    if task != "heldout":
        del out["series"]

# Four more image tasks outside CIFAR, written down before they ran: the baseline was tuned on
# each task (step and averaging, seeds 3001–3016), our method was not tuned at all (the settings of the post), 32 runs
# each (seeds 9001–9032). Targets: the baseline's mean test accuracy after 300, 1,000 and 3,000 steps, rounded down;
# the main target is the middle one. At every target the ratio uses the better of the two baseline rows, with and
# without averaging. Every task whose files are in results/other_tasks_final/ is taken.
OTHER_DIR = ROOT / "results" / "other_tasks_final"
OTHER_LABEL = {"mnist": "MNIST", "fashion_mnist": "Fashion-MNIST", "kmnist": "KMNIST", "eurosat": "EuroSAT"}
OTHER_WHAT = {"mnist": "handwritten digits", "fashion_mnist": "photos of clothes", "kmnist": "handwritten Japanese characters",
              "eurosat": "satellite photos of land use"}
results["other"] = {}
for task in OTHER_LABEL:
    bars = sorted(OTHER_DIR.glob(f"latent_adam_authors_{task}_lr*_final_curves.pt"))
    ours = OTHER_DIR / f"through_denoiser_node_26295_level0.4_adam0.075_{task}_final_curves.pt"
    if not bars or not ours.exists():
        continue
    bar_file = f"other_tasks_final/{bars[0].name[:-len('_curves.pt')]}"
    bar_lr = float(bars[0].name.split("_lr")[1].split("_")[0])
    curves, checks, _ = load(f"{bar_file}:{AVERAGED}")
    levels = [math.floor(curves["test"][checks.index(m)].mean().item()) for m in (300, 1000, 3000)]
    spec = {"label": OTHER_LABEL[task], "thresholds": levels, "main": levels[1], "second": "bar_plain",
            "parts": {"test": "test images"}}
    methods = {"bar": METHODS["bar"][:2] + ({task: f"{bar_file}:{AVERAGED}"},),
               "bar_plain": METHODS["bar_plain"][:2] + ({task: f"{bar_file}:0"},),
               "ours_300_adam": METHODS["ours_300_adam"][:2] + ({task: f"other_tasks_final/{ours.name[:-len('_curves.pt')]}"},)}
    plain = OTHER_DIR / f"through_denoiser_node_26295_level0.4_chunks0.018_{task}_final_curves.pt"
    if plain.exists():
        methods["ours_300_plain"] = METHODS["ours_300_plain"][:2] + ({task: f"other_tasks_final/{plain.name[:-len('_curves.pt')]}"},)
    out = task_data(task, spec, methods, ())
    out["what"] = OTHER_WHAT[task]
    out["bar_step"] = bar_lr
    # the drawn curves: the baseline row chosen at the main target, and ours
    chosen = out["bar_choice"]["test"][str(levels[1])]
    out["series"] = [s for s in out["series"] if s["id"] in (chosen, "ours_300_adam")]
    out["drawn_bar"] = chosen
    results["other"][task] = out

# Fixed budget: both methods decay their step by a cosine to zero over T steps; the measure is the mean test accuracy
# at the end of the full run (16 exploration runs, seeds 3001–3016). For the baseline every cell is
# the better of its two rows (no averaging, averaging 0.98). Against them: the same 16 runs with a
# constant step, accuracy at step T of a run of 3,000 steps. The baseline's constant step is its tuned cell (0.05,
# averaging 0.98); ours is Adam 0.05, the only constant-step run of the 300M model kept on these seeds (the step of
# the post, 0.075, was chosen later on the held-out classes, and its curves on these seeds were not kept).
# The baseline also ran budgets of 2,400 and 3,000 steps (step 0.03 / 0.05 / 0.08); ours
# ran up to 1,800.
BUDGETS = [600, 900, 1200, 1800, 2400, 3000]
BUDGET_STEPS = {"bar": [0.02, 0.03, 0.05, 0.08, 0.12], "ours": [0.035, 0.05, 0.075, 0.11, 0.16]}
LONG_STEPS = [0.03, 0.05, 0.08]
CONSTANT = {"bar": ("latent_adam_authors_lr0.05_tune", AVERAGED, 0.05), "ours": ("through_denoiser_node_26295_level0.4_adam0.05", "", 0.05)}


def end_accuracy(name, rows):
    """Mean and standard error over runs of the test accuracy at the last check, for the better of the rows."""
    saved = torch.load(ROOT / "results" / f"{name}_curves.pt")
    ends = [(saved["curves"][r] if r else saved["curves"])["test"][-1].float() for r in rows]
    end = max(ends, key=lambda e: e.mean().item())
    return round(end.mean().item(), 1), round((end.std() / len(end) ** 0.5).item(), 2), saved["seeds"]


budget = {"budgets": BUDGETS, "steps": BUDGET_STEPS, "accuracy": {"bar": {}, "ours": {}}, "error": {"bar": {}, "ours": {}}}
for T in BUDGETS:
    for m, lrs in BUDGET_STEPS.items():
        for lr in lrs:
            if T > 1800 and (m == "ours" or lr not in LONG_STEPS):  # not run: the cell stays empty
                budget["accuracy"][m].setdefault(str(lr), []).append(None)
                budget["error"][m].setdefault(str(lr), []).append(None)
                continue
            name = f"latent_adam_authors_lr{lr}_decay{T}" if m == "bar" else f"through_denoiser_node_26295_level0.4_adam{lr}_decay{T}"
            acc, error, seeds = end_accuracy(name, ["0", AVERAGED] if m == "bar" else [""])
            budget["accuracy"][m].setdefault(str(lr), []).append(acc)
            budget["error"][m].setdefault(str(lr), []).append(error)
            assert seeds == list(range(3001, 3017)), name
budget["seeds"] = f"{seeds[0]}–{seeds[-1]}"
budget["runs"] = len(seeds)
def best_step(m, i):
    run = [lr for lr in BUDGET_STEPS[m] if budget["accuracy"][m][str(lr)][i] is not None]
    return max(run, key=lambda lr: budget["accuracy"][m][str(lr)][i]) if run else None


budget["best_step"] = {m: [best_step(m, i) for i in range(len(BUDGETS))] for m in ("bar", "ours")}
budget["best"] = {m: [budget["accuracy"][m][str(lr)][i] if lr else None for i, lr in enumerate(budget["best_step"][m])] for m in ("bar", "ours")}
budget["best_error"] = {m: [budget["error"][m][str(lr)][i] if lr else None for i, lr in enumerate(budget["best_step"][m])] for m in ("bar", "ours")}
budget["constant"] = {}
for m, (name, row, lr) in CONSTANT.items():
    curves, checks, seeds = load(f"{name}:{row}" if row else name)
    assert seeds == list(range(3001, 3017)), name
    at = [curves["test"][checks.index(T)] for T in BUDGETS]
    budget["constant"][m] = {"step": lr, "file": name, "accuracy": [round(a.mean().item(), 1) for a in at],
                             "error": [round((a.std() / len(a) ** 0.5).item(), 2) for a in at]}
# The same comparison once on the 50 reporting runs (seeds 4001–4050):
# the best steps of the exploration runs (baseline 0.05, the better of its rows with and without averaging; ours Adam
# 0.075), a cosine decay to zero over T, the accuracy at the end of the run. This is what Figure 7 draws; the grids
# above (exploration runs) go to its data table.
REPORT_BUDGETS = {"bar": [600, 900, 1200, 1800, 2400, 3000], "ours": [600, 900, 1200, 1500, 1800]}
report = {"step": {"bar": 0.05, "ours": 0.075}, "budgets": REPORT_BUDGETS, "accuracy": {}, "error": {}}
for m, budgets in REPORT_BUDGETS.items():
    report["accuracy"][m], report["error"][m] = [], []
    for T in budgets:
        name = f"latent_adam_authors_lr0.05_decay{T}_budget" if m == "bar" else f"through_denoiser_node_26295_level0.4_adam0.075_decay{T}_budget"
        acc, error, seeds = end_accuracy(name, ["0", AVERAGED] if m == "bar" else [""])
        assert seeds == list(range(4001, 4051)), name
        report["accuracy"][m].append(acc)
        report["error"][m].append(error)
report["seeds"], report["runs"] = f"{seeds[0]}–{seeds[-1]}", len(seeds)
# twice the budget: ours at T against the baseline at 2T, measured points only
acc = {m: dict(zip(REPORT_BUDGETS[m], report["accuracy"][m])) for m in REPORT_BUDGETS}
report["twice"] = [{"ours_steps": T, "ours": acc["ours"][T], "bar_steps": 2 * T, "bar": acc["bar"][2 * T]}
                   for T in REPORT_BUDGETS["ours"] if 2 * T in acc["bar"]]
report["twice_ours_higher"] = all(c["ours"] > c["bar"] for c in report["twice"])
budget["reporting"] = report
results["budget"] = budget
print("fixed budget on the reporting runs, end accuracy:", report["accuracy"], "twice:", report["twice"])
print("fixed budget, end test accuracy (best step) and constant step at the same step:",
      {m: list(zip(BUDGETS, budget["best"][m], budget["best_step"][m], budget["constant"][m]["accuracy"])) for m in budget["best"]})

# Take it apart: the checks of what in the method works, on the 50 reporting runs of CIFAR-10 (seeds 4001–4050). Every row: steps to 66% on the test images,
# median over runs and its 95% bootstrap interval.
PARTS = {
    "bar": "latent_adam_authors_lr0.05_final98:0, average 0.98",
    "full_300": "through_denoiser_node_26295_level0.4_adam0.075_final",
    "relabel_300": "through_denoiser_node_26295_level0.4_adam0.075_permuted_final",
    "frozen_300": "through_denoiser_node_26295_level0.4_adam0.075_frozen_final",
    "no_path_300": "through_denoiser_node_26295_level0.4_adam0.075_straight_final",
    "start_300": "through_denoiser_node_26295_level0.4_adam0.05_start_final",
    "start_300_075": "through_denoiser_node_26295_level0.4_adam0.075_start_final",
    "full_30": "through_denoiser_base_16x64_level0.4_adam0.075_final",
    "frozen_30": "through_denoiser_base_16x64_level0.4_adam0.075_frozen_final",
    "no_path_30": "through_denoiser_base_16x64_level0.4_adam0.075_straight_final",
    "start_30": "through_denoiser_base_16x64_level0.4_adam0.05_start_final",
}


def median_interval(steps, draws=10000):
    """95% bootstrap interval of the median steps: runs resampled with replacement, the median of a resample is its
    lower middle value. An end that is infinite (too many runs never get there) is None."""
    x = torch.tensor(steps, dtype=torch.float64)
    pick = torch.randint(len(x), (draws, len(x)), generator=torch.Generator().manual_seed(0))
    medians = x[pick].median(1).values
    return [round(v) if math.isfinite(v) else None for v in (medians.quantile(0.025).item(), medians.quantile(0.975).item())]


# The denoiser taken out after step K (Figure 8): the first K steps are the method of the post, then the current network
# is the start of latent Adam. File names:
#   through_denoiser_node_26295_level0.4_adam0.075[_mean0.98]_off<K>_lr<L>[_warm<W>][_shell]_final_curves.pt,
# one file per K. _shell: after the hand-over latent Adam is tuned latent Adam itself (put back on the shell for the
# first 1,500 steps); _mean0.98: read out through the running mean of the latents with this coefficient; _warm<W>: its
# step grows from zero over W steps. Every K has its own continuation, the better of the two families (with and without
# the shell return) on the exploration runs, so the folder holds exactly one file per K. K = 0 is "the denoiser on
# step 0 only": its first guess, then latent Adam. results/off_at_superseded/ (rows replaced after the per-K choice)
# is not read.
OFF = sorted((ROOT / "results" / "off_at").glob("through_denoiser_node_26295_level0.4_adam0.075*_off*_final_curves.pt"),
             key=lambda f: int(f.name.split("_off")[1].split("_")[0]))
OFF_ZERO = next((f for f in OFF if f.name.split("_off")[1].split("_")[0] == "0"), None)
# With a K = 0 run, it is the "only the first guess" row of the 300M model in Figure 9; the older first-guess runs
# (latent Adam without the shell return) go to the data table.
if OFF_ZERO is not None:
    PARTS["start_300_noshell"] = PARTS.pop("start_300")
    PARTS["start_300"] = f"off_at/{OFF_ZERO.name[:-len('_curves.pt')]}"

parts = {"target": 66, "rows": {}, "start_300_step": 0.05, "start_300_shell": OFF_ZERO is not None and "_shell" in OFF_ZERO.name}
for name, source in PARTS.items():
    curves, checks, seeds = load(source)
    steps = first_crossing(curves["test"], checks, 66)
    parts.setdefault("seeds", f"{seeds[0]}–{seeds[-1]}")
    parts.setdefault("runs", len(seeds))
    assert parts["seeds"] == f"{seeds[0]}–{seeds[-1]}" and parts["runs"] == len(seeds), name
    cell = steps_cell(steps)
    parts["rows"][name] = {**cell, "interval": median_interval(steps), "file": source.partition(":")[0]}
results["parts"] = parts


def drawn(source):
    """Median test accuracy over runs at every check, and the steps-to-66% cell with its interval."""
    curves, checks, seeds = load(source)
    steps = first_crossing(curves["test"], checks, 66)
    return {"steps": checks, "median": [round(v, 2) for v in curves["test"].quantile(0.5, dim=1).tolist()],
            "cell": {**steps_cell(steps), "interval": median_interval(steps)}}, seeds


if OFF:
    off = {"ks": [], "rows": {}}
    off["full"], seeds = drawn(PARTS["full_300"])
    off["bar"], _ = drawn(PARTS["bar"])
    off["seeds"] = f"{seeds[0]}–{seeds[-1]}"
    for f in OFF:
        K = int(f.name.split("_off")[1].split("_")[0])
        assert K not in off["rows"], f"two files for K = {K}"
        row, run_seeds = drawn(f"off_at/{f.name[:-len('_curves.pt')]}")
        assert run_seeds == seeds, f.name
        row["lr"] = float(f.name.split("_lr")[1].split("_")[0])
        row["warm"] = int(f.name.split("_warm")[1].split("_")[0]) if "_warm" in f.name else 0
        row["mean"] = float(f.name.split("_mean")[1].split("_")[0]) if "_mean" in f.name else None
        row["shell"] = "_shell" in f.name
        off["ks"].append(K)
        off["rows"][K] = row
    results["off_at"] = off
    print("denoiser taken out after step K, steps to 66%:", {K: off["rows"][K]["cell"]["median"] for K in off["ks"]})
print("take it apart, steps to 66% on test images, median [95% interval] (runs reaching it):")
for name, row in parts["rows"].items():
    print(f"  {name:12s} {row['median'] or float('nan'):6.0f} {row['interval']} ({row['reached']}/{row['runs']})")

# Pretrained start: 16 networks trained with the zoo's recipe on tasks from classes 0–79, then tuned latent Adam on
# CIFAR-10 from them (exploration seeds 3001–3016).
# Grid: step 0.03 / 0.05 / 0.08 with averaging 0.98, new last layer at once ("ft") or first alone ("lpft").
saved = json.loads((ROOT / "results" / "pretrained_finetune.json").read_text())
cells = {k: v for k, v in saved.items() if k.startswith("latent ")}
best = min((k for k in cells if cells[k]["test_reached"] == 16), key=lambda k: cells[k]["test_median"])
results["pretrained_start"] = {
    "file": "results/pretrained_finetune.json", "seeds": "3001–3016", "runs": 16, "cells": len(cells),
    "best_cell": best, "best_steps": cells[best]["test_median"],
    "accuracy_marks": [300, 1000, 2000, 3000],
    "best_accuracy_300": round(max(c["accuracy"][0] for c in cells.values()), 1),
    "best_cell_accuracy_300": round(cells[best]["accuracy"][0], 1)}
tune, checks, _ = load(f"latent_adam_authors_lr0.05_tune:{AVERAGED}")
results["pretrained_start"]["random_start_accuracy_300"] = round(tune["test"][checks.index(300)].mean().item(), 1)
print("pretrained start, tuned latent Adam:", results["pretrained_start"])

(ROOT / "results" / "post_data.json").write_text(json.dumps(results, ensure_ascii=False))


# ---------------------------------------------------------------- pictures

def packed(weights, scale):
    """Weights as signed bytes in base64, value = byte / 127 * scale; the page decodes them with atob."""
    data = (weights.float() / scale).clamp(-1, 1).mul(127).round().to(torch.int8)
    return {"shape": list(data.shape), "scale": round(scale, 5), "int8": base64.b64encode(data.numpy().tobytes()).decode()}


def common_scale(*arrays):
    """One colour scale for a group of filter tiles: the 99th percentile of |w| over everything shown together."""
    return torch.cat([a.float().abs().flatten() for a in arrays]).quantile(0.99).item()


def sprite(images, columns, path):
    """uint8 images [count, 32, 32, 3] laid out row by row into one PNG."""
    rows = math.ceil(len(images) / columns)
    sheet = torch.zeros(rows * 32, columns * 32, 3, dtype=torch.uint8)
    for i, image in enumerate(images):
        sheet[32 * (i // columns):32 * (i // columns) + 32, 32 * (i % columns):32 * (i % columns) + 32] = image
    Image.fromarray(sheet.numpy()).save(path, optimize=True)
    return {"file": f"figures/{path.name}", "columns": columns, "rows": rows, "tile": 32}


def relative_change(now, start):
    return ((now.float() - start.float()).flatten(-4).norm(dim=-1) / start.float().flatten(-4).norm(dim=-1))


source = ROOT / "results" / "post_pictures.pt"
if source.exists():  # written on a GPU by src/make_post_pictures.py
    saved = torch.load(source)
    race, guess, zoo, tasks = saved["race"], saved["guess"], saved["zoo"], saved["tasks"]
    labels = race["labels"]
    pictures = {"source": "results/post_pictures.pt, written by src/make_post_pictures.py", "steps": saved["steps"],
                "levels": saved["levels"], "methods": ["ours_300_adam", "bar"], "class_names": tasks["cifar10_names"]}

    # 1. Predictions on 30 test images (the first three of every class), both methods, 50 runs.
    order = [3 * c + r for r in range(3) for c in range(10)]  # sprite: a column per class, three rows
    shown = {"labels": labels[order].tolist(), "image_index": race["image_index"][order].tolist(),
             "sprite": sprite(race["images"][order], 10, ROOT / "figures" / "race_images.png")}
    for name, memory in (("ours_300_adam", race["ours"]), ("bar", race["bar"])):
        pred = memory["pred"].long()[:, :, order]  # [steps, runs, images]
        correct = pred == labels[order]
        shown[name] = {
            "share_correct": [[round(v, 2) for v in row] for row in correct.float().mean(1).tolist()],
            "modal_label": pred.mode(1).values.tolist(),
            "first_run": pred[:, 0].tolist(),  # the run of the first seed alone
            "accuracy_all_test_images": [round(v, 1) for v in memory["accuracy"].mean(1).tolist()]}
    pictures["race"] = {"seeds": [race["seeds"][0], race["seeds"][-1]], **shown}

    # 5. What the denoiser makes of a random network, by noise level; both denoisers.
    pictures["guess"] = {"layout": "[network 4][level][filter 16][channel 3][row 3][column 3]"}
    for run, name in (("base_16x64", "30M"), ("node_26295", "300M")):
        row = guess[run]
        scale = common_scale(row["filters"], row["final_filters"], row["mean_network"], guess["start_filters"])
        pictures["guess"][name] = {
            "start": packed(guess["start_filters"], scale), "estimate": packed(row["filters"], scale),
            "after_3000_steps": packed(row["final_filters"], scale), "mean_zoo_network": packed(row["mean_network"], scale),
            "accuracy": [[round(v, 1) for v in net] for net in row["accuracy"].tolist()],
            "accuracy_after_3000_steps": [round(v, 1) for v in row["final_accuracy"].tolist()],
            "change_all_weights": [[round(v, 3) for v in net] for net in row["change"].tolist()],
            "change_first_layer": [[round(v, 3) for v in net] for net in row["change_first"].tolist()],
            "cosine_with_mean_displacement": [[round(v, 3) for v in net] for net in row["cosine_with_mean"].tolist()]}

    # 4. The zoo: first-layer filters of 64 networks at their start and after training, and 8 baseline runs on CIFAR-10.
    scale = common_scale(zoo["start"], zoo["trained"], race["bar"]["filters"][-1])
    pictures["zoo"] = {
        "start": packed(zoo["start"], scale), "trained": packed(zoo["trained"], scale),
        "accuracy": [round(v, 1) for v in zoo["accuracy"].tolist()], "classes_per_label": zoo["k"].tolist(),
        "relative_change": [round(v, 3) for v in zoo["change"].tolist()],
        "cifar10_baseline_after_3000_steps": packed(race["bar"]["filters"][-1], scale),
        "cifar10_baseline_start": packed(race["start_filters"], scale)}

    # 2. The tasks: label groups of the first 8 zoo networks, two images per CIFAR-100 class, CIFAR-10, SVHN, duplicates.
    svhn = tasks["svhn_images"]
    svhn = svhn.permute(0, 2, 3, 1) if svhn.shape[1] == 3 else svhn
    pairs = torch.stack([image for pair in tasks["pairs"] for image in (pair["cifar10"], pair["cifar100"])])
    pictures["tasks"] = {
        "groups": tasks["groups"].tolist(), "classes_per_label": tasks["k"].tolist(),
        "zoo_accuracy": [round(v, 1) for v in tasks["accuracy"].tolist()], "cifar100_names": tasks["cifar100_names"],
        "cifar100_sprite": sprite(tasks["cifar100_images"].flatten(0, 1), 20, ROOT / "figures" / "cifar100_classes.png"),
        "cifar100_sprite_layout": "tile 2 * class and 2 * class + 1: two training images of the class",
        "cifar10_sprite": sprite(tasks["cifar10_images"], 10, ROOT / "figures" / "cifar10_classes.png"),
        "svhn_sprite": sprite(svhn.to(torch.uint8), 10, ROOT / "figures" / "svhn_digits.png"),
        "duplicates_sprite": sprite(pairs, 2, ROOT / "figures" / "near_duplicates.png"),
        "duplicates_layout": "a row per excluded pair: CIFAR-10 image, CIFAR-100 image",
        "duplicates_distance": [round(pair["distance"], 4) for pair in tasks["pairs"]]}
    (ROOT / "results" / "post_pictures.json").write_text(json.dumps(pictures, ensure_ascii=False))
    print(f"results/post_pictures.json and figures/*.png written; relative change of the first layer after 3,000 steps: ours "
          f"{relative_change(race['ours']['filters'][-1], race['start_filters']).mean().item():.2f}, baseline "
          f"{relative_change(race['bar']['filters'][-1], race['start_filters']).mean().item():.2f}, zoo {zoo['change'].mean().item():.2f}")

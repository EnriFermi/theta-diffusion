"""Numbers of the figures "The race to 66%" and "Move the finish line" and of section 4 of the post: steps to the
targets, accuracy at fixed steps and mean accuracy curves of every method, from the saved accuracy curves of every run.

Reads results/*_curves.pt (one curve per run, a check every 10 steps), written by latent_adam.py (the baseline) and
through_denoiser.py (our method), and writes results/post_data.json; prints the main table. The repository ships
these curve files, so this program runs on a CPU (about 30 seconds); rerun the evaluation commands of docs/REPRODUCE.md to
recompute them.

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
                "parts": {"test": "test images", "val": "held-out training images"}},
    "heldout": {"label": "Tasks from held-out CIFAR-100 classes", "thresholds": [50, 55, 60, 63, 66], "main": 60,
                "parts": {"test": "test images of the task's classes"}},
    "svhn": {"label": "SVHN", "thresholds": [20, 64, 66, 83], "main": 66,
             "parts": {"test": "test images", "val": "held-out training images"}},
}
MARKS = [100, 300, 1000, 2000, 3000]
RUN_CURVES = ("bar", "ours_300_adam")  # methods whose single runs are drawn
STEPS = 3000  # every method ran at least this long; the article compares within it


def load(source):
    """Curves of one row: {"test": [checks, runs], "val": ...}, the steps of the checks and the seeds."""
    name, _, row = source.partition(":")
    saved = torch.load(ROOT / "results" / f"{name}_curves.pt")
    curves = saved["curves"][row] if row else saved["curves"]
    checks = saved.get("checks") or [10 * i for i in range(len(curves["test"]))]
    keep = [i for i, step in enumerate(checks) if step <= STEPS]
    return {part: curve.float()[keep] for part, curve in curves.items()}, [checks[i] for i in keep], saved["seeds"]


def steps_cell(steps):
    reached = sum(s < math.inf for s in steps)
    value = median(steps)
    finite = [s for s in steps if s < math.inf]
    return {"median": value if value < math.inf else None, "reached": reached, "runs": len(steps),
            "fastest": min(finite, default=None), "slowest": max(finite) if reached == len(steps) else None}


SHORT = {"bar": "Tuned latent Adam", "bar_plain": "Tuned latent Adam, no averaging",
         "ours_300_adam": "Through the denoiser, 300M", "ours_300_plain": "300M, fixed-length step",
         "ours_30_adam": "Through the denoiser, 30M", "ours_30_plain": "30M, fixed-length step"}
results = {"updated": "2026-12-10", "marks": MARKS, "steps_run": STEPS, "tasks": {},
           "methods": {name: {"label": label, "short": SHORT[name], "group": group}
                       for name, (label, group, _) in METHODS.items()}}
for task, spec in TASKS.items():
    out = {"label": spec["label"], "thresholds": spec["thresholds"], "main": spec["main"], "parts": spec["parts"],
           "series": [], "rows": {}}
    crossings, start = {}, None
    for name, (_, _, files) in METHODS.items():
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
        out["series"].append({"id": name, "steps": checks, "mean": [round(v, 2) for v in mean.tolist()],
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
        if name in RUN_CURVES:  # test accuracy of every run, a point every 30 steps: [runs][points]
            out.setdefault("run_curves", {"steps": checks[::3]})[name] = [[round(v, 1) for v in run]
                                                                          for run in test[::3].T.tolist()]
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
                    "pairs": len(gain)}
    results["tasks"][task] = out
    print(f"{spec['label']}, seeds {out['seeds']}, {out['runs']} runs; steps to {spec['main']}% on test images, "
          f"median (runs reaching it), ratio to the tuned baseline; accuracy after {' / '.join(map(str, MARKS))} steps")
    for name, row in out["rows"].items():
        cell = row["steps"]["test"][str(spec["main"])]
        print(f"  {name:15s} {cell['median'] or float('nan'):6.0f} ({cell['reached']:2d})  "
              f"x{row['against_bar']['test'][str(spec['main'])]['ratio'] or float('nan'):.2f}   "
              + " / ".join(f"{row['accuracy'][str(mark)]:.1f}" for mark in MARKS))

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

    # 6. First-layer filters along the run, the first three seeds; one colour scale for both methods and all steps.
    runs = 3
    scale = common_scale(race["ours"]["filters"][:, :runs], race["bar"]["filters"][:, :runs], race["start_filters"][:runs])
    change_scale = common_scale(race["ours"]["filters"][:, :runs].float() - race["start_filters"][:runs],
                                race["bar"]["filters"][:, :runs].float() - race["start_filters"][:runs])
    pictures["filters"] = {
        "seeds": race["seeds"][:runs], "layout": "[step][run][filter 16][channel 3][row 3][column 3]",
        "start": packed(race["start_filters"][:runs], scale), "change_scale": round(change_scale, 5),
        **{name: {"weights": packed(memory["filters"][:, :runs], scale),
                  "relative_change": [[round(v, 3) for v in row] for row in
                                      relative_change(memory["filters"][:, :runs], race["start_filters"][:runs]).tolist()]}
           for name, memory in (("ours_300_adam", race["ours"]), ("bar", race["bar"]))}}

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

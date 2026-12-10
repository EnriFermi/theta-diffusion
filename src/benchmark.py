"""The benchmark of Theta's authors for the diffusion optimizer: the reverse process as an optimizer of a small CNN.

The task: SmallCNN on CIFAR-10, batch 128 from the 45,834 training images of Theta's notebook, accuracy every 10 steps,
counted is the first step with accuracy of at least 66 %. Accuracy is measured on the held-out part of the training
images (4,166, unused by the authors' notebook; settings are chosen on them) and on the 10,000 test images (the
comparison with the authors).

The authors' parametrization of Theta: every run has its own initialization w0 (as in baseline.py), anchors
a = shell(encode(w0)), base = w0 - decode(a), and the weights at a latent point z are base + decode(shell(z)).
The diffusion moves x; the latent point is z = a + m + d x, where m and d are the mean and the spread of the offset,
stored with the model. A model here is a dictionary
{"denoiser": the denoiser, "mean": m [126, 128], "scale": d [126, 128]}.

A task here is a dictionary {"batch": function without arguments -> (images [runs, 128, ...], labels [runs, 128]),
"accuracy": {name: function of weights -> accuracy in percent [runs]}}; every run has its own order of batches.
One step = one computation of the task gradient on a batch (with gradient guidance the denoiser is called twice, but
the gradient is computed once).

This module holds the shared pieces: loading the benchmark data, the task loss and gradient in the latent space, the
tasks (CIFAR-10, SVHN, held-out CIFAR-100 tasks), the diffusion and Adam runs, and the summaries and figures.
"""
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from diffusion import optimize, place_features, sample, schedule
from latent import decode, encode, load_theta, shell
from tasks import (DATA, HELDOUT_POOL, SmallCNN, benchmark_cifar10, benchmark_cifar10_val, class_images, class_images_excluding,
                   draw_coarse_tasks, draw_group_tasks,
                   forward_many, group_task_batch, load_images, test_accuracy)

TARGET = 66.0
BATCH = 128
EVAL_EVERY = 10
SHELL_STEPS = 1500  # Adam on the sphere: for the first 1,500 steps z is put back on the sphere, as in Theta's notebook
LR = {"weights": 0.003, "sphere": 0.03}
AUTHORS = {"sphere": 2822, "weights": 7934}  # the authors' steps to 66 %, median of 10 runs
CHECK_SEEDS = list(range(1001, 1011))  # periodic checks during training; 2001-2010 only for the final table
ROOT = Path(__file__).resolve().parents[1]
DUPLICATES = ROOT / "results" / "cifar100_near_duplicates_of_cifar10.pt"


def load_benchmark(backbone="theta-200M", device="cuda"):
    """Everything the benchmark and the training need: SmallCNN, Theta, chunk position features, CIFAR-10 and
    CIFAR-100 on the GPU."""
    network = SmallCNN().to(device)
    theta = load_theta(network, backbone, device)
    x_train, y_train, x_test, y_test = benchmark_cifar10(device)
    x100, y100 = load_images("cifar100", True, device)
    x100_test, y100_test = load_images("cifar100", False, device)
    # CIFAR-100 images that are near copies of CIFAR-10 images never go into gradient batches (src/near_duplicates.py).
    if DUPLICATES.exists():
        excluded = torch.load(DUPLICATES)["train"]
        by_class = class_images_excluding(y100, torch.as_tensor(excluded, device=device))
        test_by_class = class_images_excluding(y100_test, torch.as_tensor(torch.load(DUPLICATES)["test"], device=device))
    else:
        excluded, by_class, test_by_class = [], class_images(y100), class_images(y100_test)
        print(f"no {DUPLICATES.name}: copies of CIFAR-10 images in CIFAR-100 are not excluded yet", flush=True)
    return {
        "network": network, "theta": theta, "place": place_features(theta), "backbone": backbone,
        "cifar10": {"train": (x_train, y_train), "val": benchmark_cifar10_val(device),
                    "test": (x_test, y_test)},
        "cifar100": {"train": (x100, y100), "test": (x100_test, y100_test), "by_class": by_class,
                     "test_by_class": test_by_class, "excluded": len(excluded)},
    }


def _task_loss(theta, network, z, images, labels, base):
    weights = decode(theta, shell(z))
    if base is not None:
        weights = {name: base[name] + weights[name] for name in weights}
    logits = forward_many(network, weights, images)
    loss = F.cross_entropy(logits.float().flatten(0, 1), labels.flatten(), reduction="none")
    return loss.view(z.shape[0], -1).mean(1)


_compiled_task_loss = torch.compile(_task_loss, dynamic=False)


def task_loss(theta, network, z, images, labels, base):
    """The mean loss of every network on its batch; weights = base + decode(shell(z)) (base=None: without base).

    z [networks, chunks, 128], images [networks, images, 3, 32, 32], labels [networks, images]. The decoder and the
    network run in bf16 through torch.compile; differentiable with respect to z.
    """
    with torch.autocast("cuda", torch.bfloat16):
        return _compiled_task_loss(theta, network, z, images, labels, base)


def task_gradient(theta, network, z, images, labels, base):
    """Gradient with respect to z of the sum over networks of the mean batch loss (task_loss), and the loss of every
    network; the gradient is float32, like z."""
    with torch.enable_grad():
        z = z.detach().float().requires_grad_()
        loss = task_loss(theta, network, z, images, labels, base)
        grad, = torch.autograd.grad(loss.sum(), z)
    return grad, loss.detach()


@torch.no_grad()
def network_weights(bench, z, base):
    """Network weights base + decode(shell(z)) in float32, for measuring accuracy."""
    weights = decode(bench["theta"], shell(z))
    return {name: base[name] + weights[name] for name in weights}


@torch.no_grad()
def anchors(bench, w0):
    """Anchors a = shell(encode(w0)) and base = w0 - decode(a): at z = a the weights are w0."""
    a = shell(encode(bench["theta"], w0)).float()
    start = decode(bench["theta"], a)
    return a, {name: w0[name] - start[name] for name in w0}


def unflatten(theta, flat):
    """Weights flattened in the order of theta["shapes"] ([networks, 14,666]) -> dictionary with a leading axis of
    networks."""
    return {name: flat[:, a:b].reshape(flat.shape[0], *shape) for name, (a, b, shape) in theta["shapes"].items()}


def latent_point(model, a, x):
    """The latent point for the diffusion variable x: z = a + m + d x."""
    return a + model["mean"] + model["scale"] * x


def diffusion_gradient(bench, model, x, a, base, images, labels):
    """Gradient of the task loss with respect to x, and the batch loss; the weights are taken at z = a + m + d x. The
    caller chooses the point x: x_t itself, the clean estimate x̂_0 or another point (diffusion.sample,
    gradient_point)."""
    grad, loss = task_gradient(bench["theta"], bench["network"], latent_point(model, a, x), images, labels, base)
    return model["scale"] * grad, loss


# ---------------------------------------------------------------- tasks

def load_svhn(bench, name="svhn"):
    """SVHN (house-number digits, 32x32, 10 labels) into bench["svhn"]: a task from another image dataset, which
    neither the networks of the dataset nor the diffusion model have seen. Split as for CIFAR-10: the last 1/12 of the
    training images are held out, accuracy is on the 26,032 test images; normalization uses the per-channel statistics
    of the SVHN training part itself. The file data/svhn/svhn.pt is prepared by `python src/prepare_svhn.py` from the
    .mat files at http://ufldl.stanford.edu/housenumbers/. name: another dataset stored the same way,
    data/<name>/<name>.pt (`python src/prepare_other_images.py`: mnist, fashion_mnist, kmnist, eurosat), into
    bench[name]."""
    device = bench["cifar10"]["train"][0].device
    parts = torch.load(DATA.parent / name / f"{name}.pt")
    (x, y), (x_test, y_test) = ((images.to(device).float().div(255), labels.to(device)) for images, labels in
                                (parts["train"], parts["test"]))
    mean, std = x.mean((0, 2, 3), keepdim=True), x.std((0, 2, 3), keepdim=True)
    x, x_test, keep = (x - mean) / std, (x_test - mean) / std, len(y) - len(y) // 12
    bench[name] = {"train": (x[:keep], y[:keep]), "val": (x[keep:], y[keep:]), "test": (x_test, y_test)}


def cifar10_task(bench, seeds, permutation=None, data="cifar10"):
    """CIFAR-10 in the split of Theta's notebook; the order of batches of every run is as in baseline.py (each run has
    its own).

    permutation (a tensor of 10 numbers) relabels the classes, for the control "a recalled network cannot do this":
    both the batches and the accuracy use the permuted labels. data="svhn": the same batches and checks on SVHN
    (load_svhn).
    """
    network = bench["network"]
    x_train, y_train = bench[data]["train"]
    relabel = (lambda y: y) if permutation is None else (lambda y: permutation.to(y.device)[y])
    generator = torch.Generator(device=x_train.device).manual_seed(seeds[0])
    state = {"order": None, "used": len(y_train)}

    def batch():
        if state["used"] + BATCH > len(y_train):
            state["order"] = torch.rand(len(seeds), len(y_train), generator=generator, device=x_train.device).argsort(1)
            state["used"] = 0
        idx = state["order"][:, state["used"]:state["used"] + BATCH]
        state["used"] += BATCH
        return x_train[idx], relabel(y_train[idx])

    def judge(part):
        x, y = bench[data][part]
        return lambda weights: test_accuracy(network, weights, x, relabel(y))

    return {"batch": batch, "accuracy": {"val": judge("val"), "test": judge("test")}}


def group_tasks(bench, count, seed, pool=HELDOUT_POOL, sizes=(1, 2, 4, 8), coarse=False):
    """`count` tasks with 10 labels from the CIFAR-100 classes in `pool` (by default the held-out 80..99), one task per
    run. A label is a random union of k classes, k from `sizes` (tasks.draw_group_tasks); with coarse, three classes of
    one coarse category (tasks.draw_coarse_tasks).

    Batches come from the CIFAR-100 training split without copies of CIFAR-10 images; accuracy is measured on the test
    images of the task's classes (100 per class).
    """
    network = bench["network"]
    x100, _ = bench["cifar100"]["train"]
    x_test, y_test = bench["cifar100"]["test"]
    generator = torch.Generator(device=x100.device).manual_seed(seed)
    groups, k = (draw_coarse_tasks(count, pool, generator, x100.device) if coarse
                 else draw_group_tasks(count, pool, generator, x100.device, sizes))
    label_of = torch.full((count, 100), -1, device=x100.device)  # label of each CIFAR-100 class per task, -1: absent
    for task, labels in enumerate(groups.tolist()):
        for label, classes in enumerate(labels):
            for c in classes:
                if c >= 0:
                    label_of[task, c] = label

    def batch():
        images, labels = group_task_batch(groups, k, bench["cifar100"]["by_class"], BATCH, generator)
        return x100[images], labels

    @torch.no_grad()
    def accuracy(weights, chunk=2000):
        correct = torch.zeros(count, device=x100.device)
        for i in range(0, len(y_test), chunk):
            logits = forward_many(network, weights, x_test[i:i + chunk].expand(count, -1, -1, -1, -1))
            target = label_of[:, y_test[i:i + chunk]]
            correct += ((logits.argmax(-1) == target) & (target >= 0)).sum(1)
        return 100 * correct / (label_of[:, y_test] >= 0).sum(1)

    return {"batch": batch, "accuracy": {"test": accuracy}, "groups": groups, "k": k}


# ---------------------------------------------------------------- runs

def first_crossing(curve, steps, threshold=TARGET):
    """First step with accuracy of at least `threshold` for every run (curve [checks, runs]); infinity if none."""
    hit = curve >= threshold
    first = torch.where(hit.any(0), hit.float().argmax(0), -1).tolist()
    return [steps[i] if i >= 0 else math.inf for i in first]


def _summary(steps, curves):
    """Accuracy curves {name: [checks, runs]} -> first crossings of 66 % and final accuracy, for every name."""
    out = {"steps": steps, "curves": {name: c.cpu() for name, c in curves.items()}}
    for name, curve in out["curves"].items():
        out[f"{name}_crossing"] = first_crossing(curve, steps)
        out[f"{name}_final"] = curve[-1].tolist()
    if "val" in curves and "test" in curves:  # honest stopping: stop when the held-out part crosses, report the test
        out["test_at_val_crossing"] = [out["curves"]["test"][steps.index(s), r].item() if s < math.inf else math.nan
                                       for r, s in enumerate(out["val_crossing"])]
    return out


def time_grid(steps, power=1.0):
    """Times of the reverse process t_0 = 1 > ... > t_K = 0: t_i = (1 - i/K)^power; power > 1 puts more steps at low
    noise."""
    return (1 - torch.arange(steps + 1, dtype=torch.float64) / steps) ** power


def run_diffusion(bench, model, steps, task, seeds, guidance=1.0, power=1.0, judges=None):
    """The reverse process of length `steps` as an optimizer, one run per seed.

    model is a dictionary: denoiser, mean, scale, gradient_point (where the gradient is computed, diffusion.sample;
    noisy by default), schedule (diffusion.schedule; missing or None means cosine) and clock, the table "loss -> noise
    level" (diffusion.level_from_loss): if a clock is given, diffusion.optimize from w0 runs instead of the reverse
    process from noise.
    Every run has its own initialization w0 (as in baseline.py) and its own starting noise x = sigma(1) eps,
    eps ~ N(0, I); the network at step 0 is at z = a + m + d x. `task` gives the gradient (its accuracies are measured
    too); `judges` are extra accuracies {name: function of weights}, for example the own task when the gradient is from
    another one. guidance = 0 switches the gradient off (it is not computed); guidance > 1 amplifies it.
    Accuracy of the network at the current estimate of the clean x: at step 0 and every 10 steps.
    """
    theta, device = bench["theta"], bench["place"].device
    judges = {**task["accuracy"], **(judges or {})}
    a, base = anchors(bench, initial_weights(seeds, device))
    table = model.get("schedule")
    x = schedule(torch.ones(()), table)[1] * torch.stack([torch.randn(theta["tokens"], 128, device=device,
                                 generator=torch.Generator(device=device).manual_seed(seed)) for seed in seeds])
    if model.get("clock") is not None:  # the optimizer starts at the initialization w0 itself: z = a, i.e. x = -m / d
        x = (-model["mean"] / model["scale"]).expand_as(x).clone()

    def gradient_at(x):
        images, labels = task["batch"]()
        return diffusion_gradient(bench, model, x, a, base, images, labels)

    def predict(x, t, grad, loss, use_grad, point, momentum=None):
        with torch.autocast("cuda", torch.bfloat16):
            return model["denoiser"](x, t, grad, loss, a, bench["place"], use_grad, point, momentum).float()

    def weights_at(x):
        return network_weights(bench, latent_point(model, a, x), base)

    eval_steps, curves = [0], {name: [judge(weights_at(x))] for name, judge in judges.items()}

    def on_step(step, clean):
        if step % EVAL_EVERY == 0 or step == steps:
            eval_steps.append(step)
            weights = weights_at(clean)
            for name, judge in judges.items():
                curves[name].append(judge(weights))

    if model.get("clock") is not None:  # model trained on its own states: the denoiser as an optimizer from w0
        x = optimize(predict, gradient_at, x, steps, model["clock"], table, on_step, model.get("drift"),
                     model.get("average"), model.get("floor"), model.get("innovation", False), model.get("own_adam"),
                     model.get("blind", False), guidance)
    else:
        x = sample(predict, gradient_at, x, time_grid(steps, power), guidance, on_step, model.get("gradient_point", "noisy"),
                   table=table)
    out = _summary(eval_steps, {name: torch.stack(c) for name, c in curves.items()})
    out["z"], out["base"], out["task"] = latent_point(model, a, x), base, task
    return out


def adam_run(bench, task, method, steps, start, stop=True, judges=None, average=0.0, on_step=None, lr=None, late=None,
             momentum=0.9, decay=False):
    """The reference optimizer from a given point, as in Theta's notebook: Adam on the weights (method="weights",
    lr 0.003, start = {"weights": weights}) or Adam on the latent vectors on the sphere (method="sphere", lr 0.03, z put
    back on the sphere for the first 1,500 steps, start = {"z": z, "base": base}, weights = base + decode(shell(z))).
    The authors' method from scratch: start = anchors(w0). stop: stop once every run has reached 66 % on every accuracy
    of the task (checked every 100 steps). average > 0 ("sphere" only): accuracy is measured not at the current point
    but at the moving average of the points shell(z) with this coefficient (the average starts at the starting point);
    the Adam trajectory itself does not change. on_step(step number, z) ("sphere" only) is called after every step.
    lr: Adam learning rate instead of the authors' one. late = (step number, learning rate): after this step the Adam
    learning rate changes to the given one. momentum: Adam's first-moment coefficient. decay: the Adam
    learning rate decays from its initial value to zero over the steps by a cosine (for comparisons at the end of a full
    run).
    """
    theta, network = bench["theta"], bench["network"]
    judges = {**task["accuracy"], **(judges or {})}
    if method == "weights":
        params = {name: w.clone().requires_grad_() for name, w in start["weights"].items()}
        optimizer = torch.optim.Adam(params.values(), lr=lr or LR["weights"], betas=(momentum, 0.999))
        current = lambda: params
    else:
        z, base = shell(start["z"]).float().clone(), start["base"]
        optimizer = torch.optim.Adam([z], lr=lr or LR["sphere"], betas=(momentum, 0.999))
        mean = z.clone()
        current = lambda: network_weights(bench, mean if average > 0 else z, base)
    eval_steps, curves = [0], {name: [judge(current())] for name, judge in judges.items()}
    for step in range(1, steps + 1):
        images, labels = task["batch"]()
        if late is not None and step == late[0] + 1:
            optimizer.param_groups[0]["lr"] = late[1]
        if decay:
            optimizer.param_groups[0]["lr"] = optimizer.defaults["lr"] * 0.5 * (1 + math.cos(math.pi * (step - 1) / steps))
        if method == "weights":
            with torch.enable_grad():
                logits = forward_many(network, params, images)
                loss = F.cross_entropy(logits.flatten(0, 1), labels.flatten(), reduction="none").view(len(labels), -1)
                grads = torch.autograd.grad(loss.mean(1).sum(), list(params.values()))
            for p, g in zip(params.values(), grads):
                p.grad = g
        else:
            z.grad = task_gradient(theta, network, z, images, labels, base)[0]
        optimizer.step()
        if method == "sphere" and step <= SHELL_STEPS:
            z.copy_(shell(z))
        if method == "sphere" and average > 0:
            mean.lerp_(shell(z), 1 - average)
        if on_step is not None:
            on_step(step, z)
        if step % EVAL_EVERY == 0:
            eval_steps.append(step)
            weights_now = current()
            for name, judge in judges.items():
                curves[name].append(judge(weights_now))
            if stop and step % 100 == 0 and all((torch.stack(curves[name]) >= TARGET).any(0).all()
                                                for name in task["accuracy"]):
                break
    return _summary(eval_steps, {name: torch.stack(c) for name, c in curves.items()})


def initial_weights(seeds, device="cuda"):
    """The usual PyTorch initialization of SmallCNN, one network per seed (as in baseline.py)."""
    nets = []
    for seed in seeds:
        torch.manual_seed(seed)
        nets.append({name: p.detach() for name, p in SmallCNN().to(device).named_parameters()})
    return {name: torch.stack([w[name] for w in nets]) for name in nets[0]}


# ---------------------------------------------------------------- summaries

def median(values):
    """Median as in baseline.py (mean of the two middle values for an even count); runs that never got there count as
    infinity."""
    v = sorted(values)
    return (v[(len(v) - 1) // 2] + v[len(v) // 2]) / 2


def ratio_interval(bar, ours, draws=10000):
    """95% bootstrap interval of the ratio of median steps (baseline / ours): runs are resampled with replacement,
    the same runs for both methods (they share the initialization and the batches). None if a median can be infinite.
    It measures the spread over initializations and batch orders of one task, not over tasks."""
    bar, ours = torch.tensor(bar), torch.tensor(ours)
    pick = torch.randint(len(bar), (draws, len(bar)), generator=torch.Generator().manual_seed(0))
    ratio = bar[pick].median(1).values / ours[pick].median(1).values  # lower middle value: finite whenever the median is
    lo, hi = ratio.quantile(0.025).item(), ratio.quantile(0.975).item()
    return [round(lo, 2), round(hi, 2)] if math.isfinite(lo) and math.isfinite(hi) else None


def run_numbers(prefix, run):
    """Numbers of one batch of runs for the log: medians of the final accuracy and of the first-crossing step, and the
    number of runs that got there."""
    out = {}
    for part in ("val", "test"):
        if f"{part}_final" not in run:
            continue
        out[f"{prefix}_{part}_accuracy_step0"] = median([c.item() for c in run["curves"][part][0]])
        out[f"{prefix}_{part}_final_accuracy"] = median(run[f"{part}_final"])
        crossing = run[f"{part}_crossing"]
        out[f"{prefix}_{part}_reached"] = sum(s < math.inf for s in crossing)
        if median(crossing) < math.inf:
            out[f"{prefix}_{part}_first_crossing_median"] = median(crossing)
    if "test_at_val_crossing" in run and median(run["val_crossing"]) < math.inf:
        out[f"{prefix}_test_accuracy_at_val_crossing"] = median([a for a in run["test_at_val_crossing"]])
    return out


def compare(bench, model, figure=None, seeds=CHECK_SEEDS, lengths=(100, 300, 1000), cache=None):
    """The full comparison during training, on seeds 1001-1010: diffusion runs of every length in `lengths` with the
    gradient on and off (CIFAR-10); controls at K = 300 (permuted labels, the gradient of another task); continuation
    of the K = 300 run by Adam on the sphere; 20 held-out CIFAR-100 tasks against Adam on the sphere.

    Returns {metric name: number}; the figure "accuracy against step" is saved to `figure`.
    cache is a dictionary that keeps the Adam runs on held-out tasks between calls (they do not depend on the model).
    """
    numbers, runs = {}, {}
    for K in lengths:
        for mode, guidance in (("grad", 1.0), ("blind", 0.0)):
            run = run_diffusion(bench, model, K, cifar10_task(bench, seeds), seeds, guidance)
            runs[K, mode] = run
            numbers.update(run_numbers(f"cifar10/K{K}_{mode}", run))
    # Steps by full runs: the shortest length K whose median final accuracy is at least 66 %.
    for mode in ("grad", "blind"):
        for part in ("val", "test"):
            done = [K for K in lengths if median(runs[K, mode][f"{part}_final"]) >= TARGET]
            if done:
                numbers[f"compare/{mode}_{part}_full_run_steps"] = min(done)
                for name, steps in AUTHORS.items():
                    numbers[f"compare/{mode}_{part}_full_run_speedup_vs_authors_{name}_{steps}"] = steps / min(done)
        for K in lengths:
            crossing = median(runs[K, mode]["test_crossing"])
            if crossing < math.inf:
                for name, steps in AUTHORS.items():
                    numbers[f"compare/K{K}_{mode}_first_crossing_speedup_vs_authors_{name}_{steps}"] = steps / crossing

    # Controls at K = 300: permuted CIFAR-10 labels; the gradient of another task (held-out CIFAR-100 classes).
    permutation = torch.randperm(10, generator=torch.Generator().manual_seed(seeds[0]))
    permuted = run_diffusion(bench, model, 300, cifar10_task(bench, seeds, permutation), seeds)
    numbers.update(run_numbers("controls/K300_permuted_labels", permuted))
    own = cifar10_task(bench, seeds)["accuracy"]
    foreign = run_diffusion(bench, model, 300, group_tasks(bench, len(seeds), seeds[0]), seeds,
                            judges={"cifar10_test": own["test"]})
    numbers["controls/K300_foreign_gradient_foreign_accuracy"] = median(foreign["test_final"])
    numbers["controls/K300_foreign_gradient_cifar10_test_accuracy"] = median(foreign["cifar10_test_final"])

    # Continuing by the authors' method: from the end of a K = 300 run, Adam on the sphere until 66 % on test images.
    start = runs[300, "grad"]
    tail = adam_run(bench, start["task"], "sphere", 5000, {"z": start["z"], "base": start["base"]})
    total = [300 + s for s in tail["test_crossing"]]
    numbers["compare/continue_K300_reached"] = sum(s < math.inf for s in total)
    if median(total) < math.inf:
        numbers["compare/continue_K300_total_steps_median"] = median(total)
        numbers["compare/continue_K300_speedup_vs_authors_sphere_2822"] = AUTHORS["sphere"] / median(total)

    # 20 held-out tasks from classes 80..99: diffusion K = 300 against Adam on the sphere from the usual initialization.
    heldout_seeds = list(range(seeds[0], seeds[0] + 20))
    tasks = lambda: group_tasks(bench, 20, seeds[0])
    diffusion_heldout = run_diffusion(bench, model, 300, tasks(), heldout_seeds)
    cache = {} if cache is None else cache
    if "heldout_adam" not in cache:
        a, base = anchors(bench, initial_weights(heldout_seeds))
        cache["heldout_adam"] = adam_run(bench, tasks(), "sphere", 3000, {"z": a, "base": base}, stop=False)
    adam = cache["heldout_adam"]
    numbers["heldout_tasks/diffusion_K300_accuracy"] = median(diffusion_heldout["test_final"])
    for steps in (300, 3000):
        accuracy = adam["curves"]["test"][adam["steps"].index(steps)]
        numbers[f"heldout_tasks/adam_sphere_{steps}_accuracy"] = median(accuracy.tolist())
        numbers[f"heldout_tasks/diffusion_K300_minus_adam_{steps}"] = (diffusion_heldout["curves"]["test"][-1]
                                                                      - accuracy).mean().item()
    if figure is not None:
        draw(bench, runs, diffusion_heldout, adam, figure)
    return numbers


def _band(axis, steps, curve, label, color, style="-"):
    """Mean over runs and a band of ±2 standard errors."""
    mean, se = curve.mean(1), curve.std(1) / curve.shape[1] ** 0.5
    axis.plot(steps, mean, style, color=color, label=label, lw=1.4)
    axis.fill_between(steps, mean - 2 * se, mean + 2 * se, color=color, alpha=0.18, lw=0)


def draw(bench, runs, diffusion_heldout, adam_heldout, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)
    axis = axes[0]
    references = reference_curves(bench["backbone"])  # the same seeds 1001-1010 and the same w0 as the diffusion runs
    for method, label, color in (("weights", "Adam on the weights", "0.45"), ("shell", "Adam on the latents, sphere", "black")):
        _band(axis, references["steps"], references[method]["test"], label, color)
    colors = {100: "tab:blue", 300: "tab:orange", 1000: "tab:green"}
    for (K, mode), run in runs.items():
        style = "-" if mode == "grad" else ":"
        label = f"diffusion K = {K}" + (", gradient off" if mode == "blind" else "")
        _band(axis, run["steps"], run["curves"]["test"], label, colors.get(K, "tab:red"), style)
    axis.axhline(TARGET, color="0.6", lw=0.8, ls="--")
    axis.set(xlabel="step (gradient evaluations)", ylabel="accuracy on the 10,000 test images, %",
             title="CIFAR-10, SmallCNN, seeds 1001-1010", ylim=(0, 75))
    axis.legend(fontsize=7, loc="upper left")
    axis = axes[1]
    _band(axis, adam_heldout["steps"], adam_heldout["curves"]["test"], "Adam on the sphere, usual initialization", "black")
    _band(axis, diffusion_heldout["steps"], diffusion_heldout["curves"]["test"], "diffusion K = 300", "tab:orange")
    axis.set(xlabel="step (gradient evaluations)", ylabel="accuracy on the task's test images, %",
             title="20 held-out tasks, CIFAR-100 classes 80..99", ylim=(0, None))
    axis.legend(fontsize=7, loc="upper left")
    for axis in axes:
        axis.set_xscale("symlog", linthresh=10)  # step 0 visible, logarithmic scale beyond
        axis.set_xlim(0, 10_000)
        axis.grid(alpha=0.2)
    figure.savefig(path, dpi=110)
    plt.close(figure)


# ---------------------------------------------------------------- the final setting, checked during training

def reference_curves(backbone, first_seed=CHECK_SEEDS[0]):
    """Curves of the reference runs `python src/baseline.py --first-seed 1001 --full`: Adam on the weights and Adam on
    the sphere, accuracy on the test images ("test") and on the held-out part of CIFAR-10 ("val") at steps 10,
    20, 30, ... (the files have no entry for step 0)."""
    out = {}
    for method in ("weights", "shell"):
        name = f"baseline_curve_{backbone}_{method}_seeds{first_seed}"
        out[method] = {"test": torch.load(ROOT / "results" / f"{name}.pt"),
                       "val": torch.load(ROOT / "results" / f"{name}_val.pt")}
    out["steps"] = [EVAL_EVERY * (i + 1) for i in range(len(out["weights"]["test"]))]
    return out


def final_numbers(bench, model, references, seeds=CHECK_SEEDS, thresholds=(55, 62, 66)):
    """The authors' final setting on seeds 1001-1010: CIFAR-10, SmallCNN, batch 128, accuracy every 10 steps.

    Diffusion: full runs of length 300 and 1000; steps to a threshold are the median first crossing in the run of
    length 1000, reported if at least 6 of 10 runs got there (otherwise the median is infinite). For the optimizer from
    w0 (a model with a clock) the long run has 3000 steps, and the accuracy at 1000, 2000 and 3000 steps is taken from
    it. Hybrid: a run of length 300, then Adam on the latent vectors on the sphere until 66 %. The reference methods on
    the same seeds come from `references` (reference_curves). Group final/ is the accuracy on the test images,
    final_val/ on the held-out part of CIFAR-10.
    """
    long, marks = (3000, (300, 1000, 2000, 3000)) if model.get("clock") is not None else (1000, (300, 1000))
    runs = {K: run_diffusion(bench, model, K, cifar10_task(bench, seeds), seeds) for K in (300, long)}
    tail = adam_run(bench, runs[300]["task"], "sphere", 5000,  # the batches continue in the same order
                    {"z": runs[300]["z"], "base": runs[300]["base"]})
    numbers = {}
    for part, prefix in (("test", "final"), ("val", "final_val")):
        numbers[f"{prefix}/accuracy_at_step_0_diffusion"] = runs[long]["curves"][part][0].mean().item()  # x = sigma(1) eps
        for K in marks:
            at = runs[K]["curves"][part][-1] if K in runs else runs[long]["curves"][part][runs[long]["steps"].index(K)]
            numbers[f"{prefix}/accuracy_after_{K}_steps_diffusion"] = at.mean().item()
            for method, name in (("weights", "adam"), ("shell", "theta_latent")):
                curve = references[method][part][references["steps"].index(K)]
                numbers[f"{prefix}/accuracy_after_{K}_steps_{name}"] = curve.mean().item()
        for threshold in thresholds:
            ending = "" if threshold == TARGET else f"_to_{threshold}"
            crossing = first_crossing(runs[long]["curves"][part], runs[long]["steps"], threshold)
            numbers[f"{prefix}/runs_reached_{threshold}_of_10"] = sum(s < math.inf for s in crossing)
            if median(crossing) < math.inf:
                numbers[f"{prefix}/steps_to_{threshold}_diffusion"] = median(crossing)
                for method, name in (("weights", "adam"), ("shell", "theta_latent")):
                    reference = median(first_crossing(references[method][part], references["steps"], threshold))
                    if reference < math.inf:
                        numbers[f"{prefix}/speedup_vs_{name}{ending}"] = reference / median(crossing)
        total = [300 + s for s in tail[f"{part}_crossing"]]
        numbers[f"{prefix}/hybrid_runs_reached_66_of_10"] = sum(s < math.inf for s in total)
        if median(total) < math.inf:
            numbers[f"{prefix}/hybrid_total_steps_to_66"] = median(total)
            for method, name in (("weights", "adam"), ("shell", "theta_latent")):
                reference = median(first_crossing(references[method][part], references["steps"]))
                if reference < math.inf:
                    numbers[f"{prefix}/hybrid_speedup_vs_{name}"] = reference / median(total)
    return numbers

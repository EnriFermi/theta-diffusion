"""The training networks of the diffusion model: many small SmallCNN networks, each trained on its own task.

Theta's parametrization (method `shell` of baseline.py): every network has its own usual initialization w0,
latent vectors a = shell(encode(w0)), base = w0 - decode(a), weights(z) = base + decode(shell(z)); at z = a the weights
are w0. Adam on z from a, lr 0.03, z put back on the sphere after each of the first 1,500 steps, exactly as the
authors do, plus a cosine decay of the learning rate to zero over the last quarter. 4,000 steps.

The task of a network: ten labels, each the union of k CIFAR-100 classes (tasks.draw_group_tasks); a batch of 128
training images of the task's classes; accuracy on the test images of those classes (99 per class after the copies are
removed). CIFAR-100 images that are near copies of CIFAR-10 images (results/cifar100_near_duplicates_of_cifar10.pt) are
excluded. Class pools: train is 0..79, heldout is 80..99, cifar10 is the usual CIFAR-10 task in the split of Theta's
notebook (a reference set only; it never goes into training the diffusion model).

Training runs Theta's decoder in bf16 (its own pass with the precomputed conditions, fast_decoder) under torch.compile;
the file stores base computed with the usual decode in float32, and accuracy is measured from the stored float16
tensors with decode in float32. Networks at chance level do not go into the file (threshold DEAD).

Output: zoo/<name>/shard_00000.pt with keys z (final latents, or their average with --average), z_start (a), base
([networks, 14,666], float16), groups, k, accuracy, loss, meta, and path (points of the trajectory, float16) with
--path-every. A file is written under a temporary name and renamed at the end, so stopping the process never leaves a
half-written file; finished files are skipped. The seed of a file is fixed by the class pool and the file number, so
different GPUs can compute disjoint ranges of numbers.

    python -u src/make_zoo.py --name train --pool train --shards 0 8
"""
import argparse
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from latent import decode, encode, load_theta, shell
from tasks import (HELDOUT_POOL, TRAIN_POOL, SmallCNN, benchmark_cifar10, class_images_excluding, draw_group_tasks,
                   forward_many, group_task_batch, load_images)

STEPS = 4000
LR = 0.03
COSINE_PART = 0.25  # the last quarter of training: cosine decay of the learning rate to zero
SHELL_STEPS = 1500
BATCH = 128
DEAD = 15.0  # accuracy in percent below which a network counts as untrained (chance is 10 %)
BACKBONE = "theta-200M"
ROOT = Path(__file__).resolve().parents[1]
ZOO = ROOT / "zoo"
DUPLICATES = ROOT / "results" / "cifar100_near_duplicates_of_cifar10.pt"
SEED_OFFSET = {"train": 0, "heldout": 1_000_000, "cifar10": 2_000_000}


def learning_rate(step, steps, lr=LR):
    """Constant, with a cosine decay to zero over the last quarter (step counts from 1)."""
    tail = COSINE_PART * steps
    done = step - (steps - tail)
    return lr if done <= 0 else lr * 0.5 * (1 + math.cos(math.pi * done / tail))


def fast_decoder(theta, dtype=torch.bfloat16):
    """A function z -> weights equal to latent.decode, without recomputing what does not depend on z.

    In Theta's decoder the adaLN conditions of every layer and the input contribution of the chunk places depend only on
    the architecture, yet decode recomputes them for every network of the batch. Here they are computed once in float32
    and cast to dtype, the type decode produces them in under autocast(dtype). Call under torch.autocast("cuda", dtype).
    """
    decoder = theta["autoencoder"].decoder
    blocks = decoder.transformer.transformer
    with torch.no_grad():
        positions = theta["positions"]
        conditions = theta["conditions"]["decoder"]
        start = torch.zeros(1, theta["tokens"], decoder.input_layer.out_features, device=positions.device)
        place = decoder.position_embedding(start, positions, extra=tuple(conditions["position_encoding_concat"])).to(dtype)
        condition = sum(conditions["adaln"])
        layers = [[c.to(dtype) for c in block.adaln(condition)] for block in blocks]
        final_shift, final_scale = [c.to(dtype) for c in decoder.transformer.final_adaln(condition)]

    def run(z):
        x = decoder.input_layer(z) + place
        for block, (shift_1, scale_1, gate_1, shift_2, scale_2, gate_2) in zip(blocks, layers):
            h = block.ln_1(x) * (1 + scale_1) + shift_1
            x = x + gate_1 * block.attn(h)
            h = block.ln_2(x) * (1 + scale_2) + shift_2
            x = x + gate_2 * block.mlp(h)
        tokens = decoder.output_layer(decoder.transformer.ln_f(x) * (1 + final_scale) + final_shift)
        flat = tokens.flatten(1)[:, theta["place"]].float()
        return {name: flat[:, a:b].reshape(z.shape[0], *shape) for name, (a, b, shape) in theta["shapes"].items()}

    return run


def flatten(theta, weights):
    """Dictionary of weights with a leading axis of networks -> [networks, 14,666] in the order of theta["shapes"]."""
    return torch.cat([weights[name].flatten(1) for name in theta["shapes"]], dim=1)


def unflatten(theta, flat):
    return {name: flat[:, a:b].reshape(flat.shape[0], *shape) for name, (a, b, shape) in theta["shapes"].items()}


def init_weights(network, count, generator):
    """`count` independent usual PyTorch initializations of Conv2d and Linear: weights and biases uniform in
    ±1/sqrt(fan_in)."""
    weights = {}
    for name, p in network.named_parameters():
        fan_in = p[0].numel() if p.dim() > 1 else network.get_parameter(name.replace("bias", "weight"))[0].numel()
        u = torch.rand(count, *p.shape, generator=generator, device=p.device)
        weights[name] = (2 * u - 1) / math.sqrt(fan_in)
    return weights


def load_pool(pool, device="cuda"):
    """Images and everything needed to draw batches and measure accuracy for tasks from the given class pool."""
    if pool == "cifar10":
        x_train, y_train, x_test, y_test = benchmark_cifar10(device)
        return {"x_train": x_train, "y_train": y_train, "x_test": x_test, "y_test": y_test}
    x_train, y_train = load_images("cifar100", True, device)
    x_test, y_test = load_images("cifar100", False, device)
    repeats = torch.load(DUPLICATES)  # CIFAR-100 images that are near copies of CIFAR-10 ones (near_duplicates.py)
    return {"x_train": x_train, "by_class": class_images_excluding(y_train, repeats["train"].to(device)),
            "x_test": x_test, "test_by_class": class_images_excluding(y_test, repeats["test"].to(device)),
            "classes": {"train": TRAIN_POOL, "heldout": HELDOUT_POOL}[pool]}


def draw_tasks(data, count, generator):
    """The networks' tasks: groups [networks, 10, 8] (class numbers, empty places -1) and k [networks]."""
    device = data["x_train"].device
    if "classes" not in data:  # CIFAR-10: label i is class i
        groups = torch.full((count, 10, 8), -1, dtype=torch.long, device=device)
        groups[:, :, 0] = torch.arange(10, device=device)
        return groups, torch.ones(count, dtype=torch.long, device=device)
    groups, k = draw_group_tasks(count, data["classes"], generator, device)
    return F.pad(groups, (0, 8 - groups.shape[2]), value=-1), k


def batch_of(data, groups, k, generator):
    """Image indices [networks, 128] and labels [networks, 128] of the next batch of every network."""
    if "by_class" not in data:
        images = torch.randint(len(data["y_train"]), (len(k), BATCH), generator=generator, device=k.device)
        return images, data["y_train"][images]
    return group_task_batch(groups, k, data["by_class"], BATCH, generator)


@torch.no_grad()
def task_accuracy(network, weights, data, groups, chunk=500):
    """Accuracy of every network in percent on the test images of its task's classes (all 10,000 for CIFAR-10)."""
    nets = groups.shape[0]
    if "test_by_class" not in data:
        images = torch.arange(len(data["y_test"]), device=groups.device).expand(nets, -1)
        labels, valid = data["y_test"].expand(nets, -1), torch.ones_like(images, dtype=torch.bool)
    else:
        per_class = data["test_by_class"].shape[1]
        images = data["test_by_class"][groups.clamp(min=0)].flatten(1)  # [networks, 10 * 8 * images per class]
        labels = torch.arange(10, device=groups.device).repeat_interleave(8 * per_class).expand(nets, -1)
        valid = (groups >= 0).repeat_interleave(per_class, dim=2).flatten(1)
    correct = torch.zeros(nets, device=groups.device)
    for i in range(0, images.shape[1], chunk):
        logits = forward_many(network, weights, data["x_test"][images[:, i:i + chunk]])
        correct += ((logits.argmax(-1) == labels[:, i:i + chunk]) & valid[:, i:i + chunk]).sum(1)
    return 100 * correct / valid.sum(1)


@torch.no_grad()
def accuracy_of(theta, network, data, z, base, groups, chunk=256):
    """Accuracy of networks with weights base + decode(z), decode in float32; z and base as given (e.g. float16)."""
    return torch.cat([task_accuracy(network, {n: w + b for (n, w), b in zip(decode(theta, z[i:i + chunk].float()).items(),
                                                                             unflatten(theta, base[i:i + chunk].float()).values())},
                                    data, groups[i:i + chunk]) for i in range(0, len(z), chunk)])


def make_step(theta, network, data):
    """Batch losses of networks at latent vectors z: weights = base + decode(shell(z)); decoder and network in bf16,
    losses in float32."""
    fast = fast_decoder(theta)

    def losses(z, base, images, labels):
        with torch.autocast("cuda", torch.bfloat16):
            weights = {name: base[name] + w for name, w in fast(shell(z)).items()}
            logits = forward_many(network, weights, data["x_train"][images])
        return F.cross_entropy(logits.float().flatten(0, 1), labels.flatten(), reduction="none").view(len(z), -1).mean(1)

    return torch.compile(losses), fast


def train(step_fn, data, a, base, groups, k, steps, generator, lr_at=learning_rate, shell_steps=SHELL_STEPS, report=None,
          pull=0.0, eps=1e-8, average="none", path_every=0):
    """Adam on the latent vectors of all networks at once, from a; returns z and the mean loss over the last 100 steps.

    lr_at(step, steps) is Adam's learning rate: a number or a tensor [networks] (one schedule per network).
    shell_steps: for how many first steps z is put back on the sphere, a number or a tensor [networks].
    report(step, z) is called every 1,000 steps.
    pull: a pull towards the reference point after the Adam step, z <- z - lr * pull * (z - a); eps: Adam's eps (a large
    eps does not move coordinates with a vanishing gradient). The defaults are exactly the authors' method.
    average: what to return instead of the last point: "last" is the mean of shell(z) over the last 1,000 steps, "ema"
    the exponential moving average of shell(z) with coefficient 0.999 (from the first step); "none" the last point.
    path_every > 0: a third result holds the trajectory points shell(z) at steps 0, path_every, 2 * path_every, ...,
    steps in float16 [networks, points, chunks, 128]; they accumulate on the GPU without a synchronization per point.
    """
    z = a.clone().requires_grad_()
    m, v = torch.zeros_like(z), torch.zeros_like(z)
    beta1, beta2 = 0.9, 0.999
    last = torch.zeros(len(z), device=z.device)
    mean = torch.zeros_like(z)
    path = None
    if path_every > 0:
        path = torch.empty(len(z), steps // path_every + 1, *z.shape[1:], dtype=torch.float16, device=z.device)
        path[:, 0] = a  # a is already on the sphere; equals z_start
    for step in range(1, steps + 1):
        images, labels = batch_of(data, groups, k, generator)
        loss = step_fn(z, base, images, labels)
        grad, = torch.autograd.grad(loss.sum(), z)
        with torch.no_grad():
            lr = lr_at(step, steps)
            lr = lr[:, None, None] if torch.is_tensor(lr) else lr
            # Adam as in torch.optim.Adam, but the learning rate may differ per network.
            m.lerp_(grad, 1 - beta1)
            v.lerp_(grad * grad, 1 - beta2)
            z -= lr * (m / (1 - beta1 ** step)) / ((v / (1 - beta2 ** step)).sqrt() + eps)
            if pull > 0:
                z -= lr * pull * (z - a)
            if torch.is_tensor(shell_steps):
                z.copy_(torch.where((step <= shell_steps)[:, None, None], shell(z), z))
            elif step <= shell_steps:
                z.copy_(shell(z))
            if step > steps - 100:
                last += loss.detach() / 100
            if average == "ema":
                mean = shell(z) if step == 1 else mean.lerp_(shell(z), 0.001)
            elif average == "last" and step > steps - 1000:
                mean += shell(z) / 1000
            if path is not None and step % path_every == 0:
                path[:, step // path_every] = shell(z)
        if report is not None and step % 1000 == 0:
            report(step, z.detach())
    result = z.detach() if average == "none" else mean
    return (result, last) if path is None else (result, last, path)


@torch.no_grad()
def start_point(theta, fast, network, count, generator):
    """Usual initializations w0, latent vectors a = shell(encode(w0)) and offsets base = w0 - decode(a).

    base32 uses the usual decode in float32 (stored in the file); base16 uses the bf16 training decoder, so that
    training starts exactly at w0.
    """
    w0 = init_weights(network, count, generator)
    a = shell(encode(theta, w0))
    base32 = flatten(theta, w0) - flatten(theta, decode(theta, a))
    with torch.autocast("cuda", torch.bfloat16):
        start = fast(a)
    base16 = {name: w0[name] - start[name] for name in w0}
    return a, base32, base16


def make_shard(theta, network, data, step_fn, fast, pool, nets, steps, seed, chunk, pull=0.0, eps=1e-8, average="none",
               path_every=0):
    """One file of the zoo: `nets` networks trained in batches of `chunk`; untrained networks are dropped."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    groups, k = draw_tasks(data, nets, generator)
    a, base32, base16 = start_point(theta, fast, network, nets, generator)
    began = time.time()
    z, loss, path = [], [], []
    for i in range(0, nets, chunk):
        def report(step, _):
            if step % 2000 == 0:
                print(f"    networks {i}..{min(i + chunk, nets) - 1}: step {step} of {steps}, "
                      f"{(time.time() - began) / 60:.1f} min", flush=True)

        part = {name: w[i:i + chunk] for name, w in base16.items()}
        out = train(step_fn, data, a[i:i + chunk], part, groups[i:i + chunk], k[i:i + chunk], steps, generator,
                    report=report, pull=pull, eps=eps, average=average, path_every=path_every)
        z.append(out[0])
        loss.append(out[1])
        if path_every > 0:
            path.append(out[2].cpu())
    z, base, a = shell(torch.cat(z)).half(), base32.half(), a.half()
    accuracy = accuracy_of(theta, network, data, z, base, groups)
    keep = accuracy >= DEAD
    result = {"z": z[keep], "z_start": a[keep], "base": base[keep], "groups": groups[keep].short(), "k": k[keep].short(),
              "accuracy": accuracy[keep].float(), "loss": torch.cat(loss)[keep].float()}
    result = {name: value.cpu() for name, value in result.items()}
    if path_every > 0:
        result["path"] = torch.cat(path)[keep.cpu()]
    result["meta"] = {"steps": steps, "lr": LR, "shell_steps": SHELL_STEPS, "batch": BATCH, "pull": pull,
                      "adam_eps": eps, "average": average, "path_every": path_every,
                      "schedule": "constant, cosine decay to zero over the last quarter",
                      "backbone": BACKBONE, "pool": pool, "seed": seed, "trained": nets, "dropped": int((~keep).sum()),
                      "dead_threshold": DEAD, "weights": "base + decode(z), base = w0 - decode(z_start)",
                      "excluded": "CIFAR-100 images in results/cifar100_near_duplicates_of_cifar10.pt"}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True, help="name of the set: folder zoo/<name>")
    parser.add_argument("--pool", required=True, choices=["train", "heldout", "cifar10"])
    parser.add_argument("--shards", type=int, nargs=2, required=True,
                        help="file numbers: from (inclusive) to (exclusive)")
    parser.add_argument("--nets", type=int, default=2048, help="networks trained per file (untrained ones are dropped)")
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--chunk", type=int, default=1024,
                        help="networks trained together; not faster per network beyond this, about 45 GB at 1,024")
    parser.add_argument("--pull", type=float, default=0.0,
                        help="pull towards the reference point: z <- z - lr * pull * (z - a)")
    parser.add_argument("--adam-eps", type=float, default=1e-8, help="Adam's eps on z")
    parser.add_argument("--average", default="none", choices=["none", "last", "ema"],
                        help="target: the last point, the mean over the last 1,000 steps, or the exponential moving "
                             "average 0.999")
    parser.add_argument("--path-every", type=int, default=0,
                        help="store trajectory points shell(z) every N steps in the field path (0: do not store)")
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    out = ZOO / args.name
    out.mkdir(parents=True, exist_ok=True)
    data = load_pool(args.pool)
    network = SmallCNN().cuda()
    theta = load_theta(network, BACKBONE)
    step_fn, fast = make_step(theta, network, data)
    print(f"set {args.name}: classes {args.pool}, files {args.shards[0]}..{args.shards[1] - 1}, {args.nets} networks "
          f"each, {args.steps} steps, folder {out}", flush=True)
    for shard in range(*args.shards):
        path = out / f"shard_{shard:05d}.pt"
        if path.exists():
            continue
        began = time.time()
        result = make_shard(theta, network, data, step_fn, fast, args.pool, args.nets, args.steps,
                            SEED_OFFSET[args.pool] + shard, args.chunk, args.pull, args.adam_eps, args.average,
                            args.path_every)
        torch.save(result, path.with_suffix(".tmp"))
        path.with_suffix(".tmp").rename(path)
        acc, k = result["accuracy"], result["k"]
        by_k = ", ".join(f"k={s}: {acc[k == s].mean():.1f} %" for s in (1, 2, 4, 8) if (k == s).any())
        minutes = (time.time() - began) / 60
        print(f"{path.name}: kept {len(acc)} of {args.nets} networks (dropped {result['meta']['dropped']} below "
              f"{DEAD:.0f} %), {minutes:.1f} min, {60 * args.nets / minutes:.0f} networks per hour; accuracy "
              f"{acc.mean():.1f} ± {acc.std():.1f} % ({by_k}); loss {result['loss'].mean():.3f}", flush=True)

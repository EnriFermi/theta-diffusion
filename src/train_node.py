"""Training the denoiser on a machine with several GPUs, unattended: training and checkpoints only, no checks.

The training step is the same as in train.py; for a batch of networks of the zoo:
    x_0 = (u - a - m) / d;  t = r^p, r uniform on [0, 1];  x_t = alpha(t) x_0 + sigma(t) eps
    the gradient of the task loss with respect to x_t, and the batch loss, at z_t = a + m + d x_t on 128 images of the
        network's own task
    the denoiser sees x_t, the gradient, a, the chunk places, t and the loss, and predicts v = alpha eps - sigma x_0
    loss = mean squared error of v; with --function-weight lambda > 0 it adds lambda * mean of alpha(t)^2 * the task
        loss at the clean estimate x0_hat = alpha x_t - sigma v on a fresh batch of images
The batch is split between GPUs: every process draws its own --batch networks, and the gradients of the denoiser are
averaged (DistributedDataParallel). The processes read RANK, WORLD_SIZE, MASTER_ADDR and MASTER_PORT; the original
run on a 4-GPU machine set them with a separate launcher script, and torchrun sets the same variables. Without them
this is an ordinary single-GPU run.

    python src/train_node.py --size 300 --function-weight 1 --evaluate                              # one GPU
    torchrun --nproc_per_node 4 src/train_node.py --size 300 --function-weight 1 --evaluate         # 4 GPUs

The zoo zoo/train must be ready (make_zoo.py); it is read once into CPU memory.

The state is runs/node/checkpoint.pt (the folder is --out): weights, moving average of the weights, AdamW state, m and
d, step, training hours. It is written every --save-minutes minutes, on stopping (SIGTERM, Ctrl-C or the appearance of
a file runs/node/STOP) and at the end. Starting again resumes from it on any number of GPUs. At the end
runs/node/final.pt (moving average of the weights, m, d, settings: everything the reverse process needs) and, with
--evaluate, runs/node/final_numbers.txt: the authors' Theta setting on CIFAR-10 against Adam (benchmark.final_numbers).
"""
import argparse
import copy
import os
import signal
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F

from benchmark import BATCH, diffusion_gradient, latent_point, load_benchmark, task_loss, unflatten
from diffusion import Denoiser, schedule
from tasks import group_task_batch

ROOT = Path(__file__).resolve().parents[1]
SIZES = {30: dict(width=512, depth=10, heads=8), 85: dict(width=768, depth=12, heads=12),
         300: dict(width=1024, depth=24, heads=16)}  # millions of parameters -> width, layers, heads
GRAD_OFF = 0.1  # share of examples with the gradient switched off
SCALE_FLOOR = 0.1  # the spread of a coordinate is at least this share of its median
KEYS = ("z", "z_start", "base", "groups", "k")
STOP_CHECK = 5  # every this many steps the processes agree whether to stop

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--size", type=int, default=300, choices=sorted(SIZES), help="millions of denoiser parameters")
parser.add_argument("--batch", type=int, default=256, help="networks per batch on one GPU")
parser.add_argument("--lr", type=float, default=2e-4)
parser.add_argument("--warmup", type=int, default=2000)
parser.add_argument("--t-power", type=float, default=1.0, help="t = r^p; p > 1 gives more examples at low noise")
parser.add_argument("--function-weight", type=float, default=0.0, help="weight of the task loss at the estimate x0_hat")
parser.add_argument("--hours", type=float, default=96, help="total hours of training, resumptions included")
parser.add_argument("--save-minutes", type=float, default=15)
parser.add_argument("--log-every", type=int, default=500, help="one line about the progress every this many steps")
parser.add_argument("--zoo", default="zoo/train")
parser.add_argument("--out", default="runs/node")
parser.add_argument("--backbone", default="theta-200M")
parser.add_argument("--evaluate", action="store_true", help="at the end compute the authors' setting on CIFAR-10")
args = parser.parse_args()

rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
torch.cuda.set_device(rank % torch.cuda.device_count())
if world > 1:  # NCCL does not allow two processes on one GPU; for such a test set DIST_BACKEND=gloo
    dist.init_process_group(os.environ.get("DIST_BACKEND", "nccl"))
device = "cuda"
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
out = ROOT / args.out
out.mkdir(parents=True, exist_ok=True)

bench = load_benchmark(args.backbone, device)
theta, network, place = bench["theta"], bench["network"], bench["place"]
x100, by_class = bench["cifar100"]["train"][0], bench["cifar100"]["by_class"]

# The zoo stays in CPU memory; only the drawn batch goes to the GPU.
shards = [torch.load(p, map_location="cpu") for p in sorted((ROOT / args.zoo).glob("shard_*.pt"))]
zoo = {key: torch.cat([s[key] for s in shards]) for key in KEYS}
zoo["groups"], zoo["k"] = zoo["groups"].long(), zoo["k"].long()
del shards


def shift_statistics(chunk=4096):
    """Mean m and spread d of the offset u - a per coordinate [126, 128]; d is at least SCALE_FLOOR of its median."""
    total, square = 0.0, 0.0
    for i in range(0, len(zoo["z"]), chunk):
        shift = zoo["z"][i:i + chunk].to(device).float() - zoo["z_start"][i:i + chunk].to(device).float()
        total, square = total + shift.sum(0), square + shift.pow(2).sum(0)
    mean = total / len(zoo["z"])
    scale = (square / len(zoo["z"]) - mean ** 2).clamp(min=0).sqrt()
    return {"mean": mean, "scale": scale.clamp(min=SCALE_FLOOR * scale.median())}


torch.manual_seed(0)  # the same initial weights in all processes
denoiser = Denoiser(**SIZES[args.size]).to(device)
ema = copy.deepcopy(denoiser).requires_grad_(False) if rank == 0 else None
optimizer = torch.optim.AdamW(denoiser.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=0.01, fused=True)
step, hours_before = 0, 0.0
checkpoint_path = out / "checkpoint.pt"
if checkpoint_path.exists():
    state = torch.load(checkpoint_path, map_location=device)
    denoiser.load_state_dict(state["denoiser"])
    optimizer.load_state_dict(state["optimizer"])
    if rank == 0:
        ema.load_state_dict(state["ema"])
    shift, step, hours_before = state["shift"], state["step"], state["hours"]
    del state
else:  # m and d are computed once, then taken from the checkpoint
    shift = shift_statistics() if rank == 0 else {key: torch.zeros(zoo["z"].shape[1:], device=device) for key in ("mean", "scale")}
    if world > 1:
        for value in shift.values():
            dist.broadcast(value, 0)
model = denoiser if world == 1 else torch.nn.parallel.DistributedDataParallel(denoiser, device_ids=[torch.cuda.current_device()])
model = torch.compile(model)
params = list(denoiser.parameters())
ema_params = list(ema.parameters()) if rank == 0 else None
began = time.time()
hours = lambda: hours_before + (time.time() - began) / 3600


def save_checkpoint():
    state = {"denoiser": denoiser.state_dict(), "ema": ema.state_dict(), "optimizer": optimizer.state_dict(),
             "shift": shift, "step": step, "hours": hours(), "size": args.size, "args": vars(args)}
    torch.save(state, checkpoint_path.with_suffix(".tmp"))
    checkpoint_path.with_suffix(".tmp").rename(checkpoint_path)


stop = {"asked": False, "signal": False}
for number in (signal.SIGTERM, signal.SIGINT):
    signal.signal(number, lambda *_: stop.update(asked=True, signal=True))
if rank == 0:
    print(f"{len(zoo['z'])} networks in the zoo, denoiser {sum(p.numel() for p in params) / 1e6:.0f} M parameters, "
          f"{world} GPUs, {world * args.batch} networks per batch, from step {step} ({hours_before:.2f} h)", flush=True)

generator = torch.Generator(device=device).manual_seed(1 + step + 1_000_003 * rank)  # own nets and noise
cpu_generator = torch.Generator().manual_seed(1 + step + 1_000_003 * rank)
loss_sum, function_sum, interval_began, interval_step, last_save = 0.0, 0.0, time.time(), step, time.time()
while True:
    step += 1
    idx = torch.randint(len(zoo["z"]), (args.batch,), generator=cpu_generator)
    nets = {key: zoo[key][idx].to(device, non_blocking=True) for key in KEYS}
    t = torch.rand(args.batch, device=device, generator=generator) ** args.t_power
    eps = torch.randn(nets["z"].shape, device=device, generator=generator)
    a = nets["z_start"].float()
    x0 = (nets["z"].float() - a - shift["mean"]) / shift["scale"]
    alpha, sigma = (s[:, None, None] for s in schedule(t))
    x_t = alpha * x0 + sigma * eps
    base = unflatten(theta, nets["base"].float())
    images, labels = group_task_batch(nets["groups"], nets["k"], by_class, BATCH, generator)
    grad, noisy_loss = diffusion_gradient(bench, shift, x_t, a, base, x100[images], labels)
    use = (torch.rand(args.batch, device=device, generator=generator) >= GRAD_OFF).float()
    with torch.autocast("cuda", torch.bfloat16):
        v = model(x_t, t, grad, noisy_loss, a, place, use).float()
    loss = F.mse_loss(v, alpha * eps - sigma * x0)
    if args.function_weight > 0:
        clean = alpha * x_t - sigma * v  # the estimate x0_hat in float32
        images, labels = group_task_batch(nets["groups"], nets["k"], by_class, BATCH, generator)
        function = task_loss(theta, network, latent_point(shift, a, clean), x100[images], labels, base)
        loss = loss + args.function_weight * (alpha.flatten() ** 2 * function).mean()
        function_sum += function.detach().mean()
    loss_sum += loss.detach()
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    for group in optimizer.param_groups:
        group["lr"] = args.lr * min(1.0, step / args.warmup)
    optimizer.step()
    if rank == 0:
        torch._foreach_lerp_(ema_params, params, 1 - min(0.9999, (1 + step) / (10 + step)))  # moving average, warmup
        if step % args.log_every == 0:
            count = step - interval_step
            print(f"step {step}, {hours():.2f} h: loss {loss_sum.item() / count:.4f}" +
                  (f", task loss at x0_hat {function_sum.item() / count:.3f}" if args.function_weight > 0 else "") +
                  f", {count / (time.time() - interval_began):.2f} steps per second", flush=True)
            loss_sum, function_sum, interval_began, interval_step = 0.0, 0.0, time.time(), step
        if time.time() - last_save > 60 * args.save_minutes:
            save_checkpoint()
            last_save = time.time()
    if step % STOP_CHECK == 0:  # all processes stop at the same step
        asked = stop["asked"] or (out / "STOP").exists() or hours() >= args.hours
        if world > 1:
            flag = torch.tensor([float(asked)], device=device)
            dist.all_reduce(flag, dist.ReduceOp.MAX)
            asked = flag.item() > 0
        if asked:
            break

if rank == 0:
    save_checkpoint()
    torch.save({"ema": ema.state_dict(), "shift": shift, "step": step, "hours": hours(), "size": args.size,
                "args": vars(args)}, out / "final.pt")
    print(f"stopped at step {step}, {hours():.2f} h: saved {checkpoint_path.name} and final.pt", flush=True)
if world > 1:
    dist.destroy_process_group()
if rank == 0 and args.evaluate and not stop["signal"]:
    from benchmark import final_numbers, reference_curves
    numbers = final_numbers(bench, {**shift, "denoiser": ema}, reference_curves(args.backbone))
    (out / "final_numbers.txt").write_text("".join(f"{name}: {value:.6g}\n" for name, value in numbers.items()))
    print(f"final setting: {out / 'final_numbers.txt'}", flush=True)

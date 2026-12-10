"""Fine-tuning the denoiser on the states of its own optimization: how the checkpoint ft_early_300 of the post was made.

Optimization through the denoiser (src/through_denoiser.py) moves a variable y by Adam steps along J^T g, and the
network is read from the estimate x̂_0 = D(alpha(t) y, t). The denoiser itself was trained only on noised solutions of
the zoo, x_t = alpha x_0 + sigma eps; the points alpha(t) y that the optimization passes through are made differently
(the offset of y from a solution is not Gaussian noise). Here every training batch has two parts:
  --fresh networks: noised solutions of the zoo, with the loss of training: mean square error of the output +
          alpha(t)^2 * task loss of the network at the estimate (as train.py --gradient-off 1 --function-weight 1);
  --states states: the variables y of optimizations run by the model itself: an initialization of a zoo network
          (a, base), a random task from the training classes of CIFAR-100 (0-79), start y = -m / d, a constant level t.
          A state steps exactly as in src/through_denoiser.py: the gradient of a mini-batch of the task's training
          images at the estimate x̂_0, back through the denoiser to y (J^T g), an Adam step. No gradient flows through
          the steps. After --episode steps a state starts over with another network and another task.
What the denoiser learns on the states:
  --ahead 0: the task loss at the estimate on a judge batch; --judge seen - training images of the task, --judge
          unseen - CIFAR-100 test images of the same classes. In both versions the model gets round it by memorizing
          the judge's images: the start of a CIFAR-10 run gets faster and its end gets worse (also when late states
          are not trained at all). With --judge-until A only states younger than A steps are judged, and for the
          others the estimate is tied to the estimate of the original (frozen) model in the same state: squared
          difference, summed over the 128 coordinates of a chunk;
  --ahead D > 0: no images in the objective. From the state D steps back, y_{k-D}, the denoiser learns to give the
          optimization's answer at the current step - the running mean 0.99 of the estimates x̂_0 (what
          through_denoiser.py measures accuracy on); loss: squared difference (summed over the 128 coordinates of a
          chunk), the target without gradient. The task loss on the judge's images is then only printed.
CIFAR-10 takes no part in this training, and the denoiser's gradient input stays switched off.
The weights start from the moving average of the source checkpoint; the result is runs/<--run>/checkpoint.pt in the
form that through_denoiser.py reads (its "step" is the source's step plus the fine-tuning steps).

ft_early_300 of the post: the 300M checkpoint at step 26,295, judge on the task's training images up to step 150 of a
state, all else at the defaults. The original run was limited to 90 minutes on one H100 and made 10,708 fine-tuning
steps (training step 37,003); --steps 10708 repeats that length on any GPU:

    python src/finetune_on_states.py --source runs/node_26295/checkpoint.pt --run ft_early_300 \\
        --judge seen --judge-until 150 --steps 10708

It reads every 4th file of the zoo (--zoo, --every) into memory; the original run held 18,429 networks.
"""
import argparse
import copy
import time
from pathlib import Path

import torch
import torch._functorch.config
import torch.nn.functional as F

from benchmark import BATCH, diffusion_gradient, latent_point, load_benchmark, task_loss, unflatten
from diffusion import Denoiser, adam_direction, clean_estimate, no_moments, running_mean, schedule
from tasks import TRAIN_POOL, draw_group_tasks, group_task_batch

ROOT = Path(__file__).resolve().parents[1]

SIZES = {30: dict(width=512, depth=10, heads=8), 300: dict(width=1024, depth=24, heads=16)}
KEYS = ("z", "z_start", "base", "groups", "k")
EDGES = (0, 30, 100, 300, 1000)  # the log groups the state losses by the number of optimization steps already made

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--source", required=True, help="source checkpoint")
parser.add_argument("--run", required=True, help="name of the result: runs/<name>/checkpoint.pt")
parser.add_argument("--minutes", type=float, default=45, help="time limit of the fine-tuning")
parser.add_argument("--steps", type=int, default=None, help="stop after this many fine-tuning steps instead of the time limit")
parser.add_argument("--fresh", type=int, default=128, help="noised solutions of the zoo per batch")
parser.add_argument("--states", type=int, default=128, help="states of own optimizations per batch")
parser.add_argument("--level", type=float, default=0.4, help="noise level t of the states")
parser.add_argument("--step", type=float, default=0.075, help="Adam step on y, in the units of the latent vectors")
parser.add_argument("--episode", type=int, default=1500, help="steps of one optimization")
parser.add_argument("--judge", default="unseen", choices=["unseen", "seen"], help="on which images of the task the estimate is judged")
parser.add_argument("--judge-until", type=int, default=None,
                    help="judge only states younger than this many steps, tie the others to the source model")
parser.add_argument("--ahead", type=int, default=0, help="how many steps ahead to predict the answer of the optimization (0: the judge)")
parser.add_argument("--weight", type=float, default=1.0, help="weight of the loss of the prediction ahead or of the tie to the source model")
parser.add_argument("--lr", type=float, default=1e-4)
parser.add_argument("--ema", type=float, default=0.999)
parser.add_argument("--zoo", default="zoo/train", help="folder with the zoo files shard_*.pt")
parser.add_argument("--every", type=int, default=4, help="every such file of the zoo is loaded into memory")
parser.add_argument("--seed", type=int, default=0, help="random numbers of the fine-tuning: noise, tasks, order of networks")
args = parser.parse_args()

device = "cuda"
torch._functorch.config.donated_buffer = False  # two backward passes go through the graph of the denoiser: to y and to the weights
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
bench = load_benchmark("theta-200M", device)
theta, network, place = bench["theta"], bench["network"], bench["place"]
by_class = bench["cifar100"]["by_class"]
x100 = torch.cat([bench["cifar100"]["train"][0], bench["cifar100"]["test"][0]])  # the test images come after the training images
judge_by_class = len(bench["cifar100"]["train"][0]) + bench["cifar100"]["test_by_class"] if args.judge == "unseen" else by_class

parts = []
for path in sorted(Path(args.zoo).glob("shard_*.pt"))[::args.every]:
    shard = torch.load(path, map_location="cpu")
    parts.append({key: shard[key] for key in KEYS})
    del shard
zoo = {key: torch.cat([part[key] for part in parts]) for key in KEYS}
del parts
size = len(zoo["z"])

state = torch.load(args.source, map_location=device)
shift = state["shift"]
denoiser = Denoiser(**SIZES[state["size"]]).to(device)
denoiser.load_state_dict(state["ema"])
ema = copy.deepcopy(denoiser).requires_grad_(False)
source = copy.deepcopy(denoiser).requires_grad_(False) if args.judge_until else None  # the source model, for the tie
optimizer = torch.optim.AdamW(denoiser.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=0.01, fused=True)
model = torch.compile(denoiser)
params, ema_params = list(denoiser.parameters()), list(ema.parameters())
folder = ROOT / "runs" / args.run
folder.mkdir(parents=True, exist_ok=True)
print(f"{size} networks of the zoo; source checkpoint: step {state['step']}; batch {args.fresh} + {args.states}", flush=True)

generator = torch.Generator(device=device).manual_seed(args.seed)
cpu_generator = torch.Generator().manual_seed(args.seed)
fresh, own = args.fresh, args.states
start = -shift["mean"] / shift["scale"]  # z = a: the network at this point is the initialization itself
idx = torch.randint(size, (own,), generator=cpu_generator)
pool = {"a": zoo["z_start"][idx].to(device).float(), "base": zoo["base"][idx].to(device).float(),
        "y": start.expand(own, -1, -1).clone(),
        "left": 1 + torch.randint(args.episode, (own,), device=device, generator=generator)}  # the optimizations end at staggered steps
pool["groups"], pool["k"] = draw_group_tasks(own, TRAIN_POOL, generator, device)
pool.update(no_moments(pool["y"]))
pool["total"] = torch.zeros_like(pool["y"])  # running sum of the estimates: the answer of the optimization is their running mean
history = torch.zeros(args.ahead, *pool["y"].shape, device=device)  # the states of the last --ahead steps, in a ring
t_own = torch.full((own,), args.level, device=device)
alpha_own = schedule(t_own)[0][:, None, None]
step_size = args.step / shift["scale"]
edges = torch.tensor(EDGES, device=device, dtype=torch.float32)
distance = lambda a, b: (a - b).pow(2).sum(2).mean(1)  # squared distance between estimates: sum over the coordinates of a chunk


def save():
    torch.save({"ema": ema.state_dict(), "shift": shift, "schedule": None, "size": state["size"],
                "step": state["step"] + step, "args": vars(args) | {"memory": False}}, folder / "checkpoint.tmp")
    (folder / "checkpoint.tmp").rename(folder / "checkpoint.pt")


step, began, interval, saved = 0, time.time(), time.time(), time.time()
sums, in_age = torch.zeros(3, device=device), torch.zeros(len(EDGES), device=device)
by_age, step_by_age, extra_by_age, in_extra = (torch.zeros(len(EDGES), device=device) for _ in range(4))
while (step < args.steps) if args.steps else (time.time() - began < 60 * args.minutes):
    step += 1
    idx = torch.randint(size, (fresh + own,), generator=cpu_generator)
    nets = {key: zoo[key][idx].to(device) for key in KEYS}  # the first `fresh` are solutions, the rest networks for new optimizations
    a = nets["z_start"][:fresh].float()
    x0 = (nets["z"][:fresh].float() - a - shift["mean"]) / shift["scale"]
    t = torch.rand(fresh, device=device, generator=generator)
    eps = torch.randn(x0.shape, device=device, generator=generator)
    alpha, sigma = (s[:, None, None] for s in schedule(t))
    x_t = alpha * x0 + sigma * eps
    target = (alpha * eps - sigma * x0) / (alpha ** 2 + sigma ** 2).sqrt()

    y = pool["y"].clone().requires_grad_()
    slot = step % max(args.ahead, 1)
    past = [alpha_own * history[slot]] if args.ahead else []  # the states --ahead steps back (garbage for young optimizations)
    x_in = torch.cat([x_t, alpha_own * y] + past)
    t_in, a_in = torch.cat([t, t_own] + [t_own] * len(past)), torch.cat([a, pool["a"]] + [pool["a"]] * len(past))
    zeros, ones = torch.zeros_like(x_in), torch.ones(len(x_in), device=device)
    with torch.autocast("cuda", torch.bfloat16):
        v = model(x_in, t_in, zeros, ones, a_in, place, 0 * ones, zeros).float()  # no gradient at the input
    estimate = clean_estimate(v, x_in, t_in)
    mse = F.mse_loss(v[:fresh], target)
    now = estimate[fresh:fresh + own]  # estimates in the current states
    age = torch.bucketize(pool["count"], edges, right=True) - 1  # how many steps the state has made
    images, labels = group_task_batch(nets["groups"][:fresh].long(), nets["k"][:fresh].long(), by_class, BATCH, generator)
    judge_images, judge_labels = group_task_batch(pool["groups"], pool["k"], judge_by_class, BATCH, generator)
    if args.ahead:
        function = task_loss(theta, network, latent_point(shift, a, estimate[:fresh]), x100[images], labels,
                             unflatten(theta, nets["base"][:fresh].float()))
        with torch.no_grad():  # only for the log
            judged = task_loss(theta, network, latent_point(shift, pool["a"], now), x100[judge_images], judge_labels,
                               unflatten(theta, pool["base"]))
        loss = mse + (alpha.flatten() ** 2 * function).mean()
    else:  # solutions on the training images of their tasks, states on the judge's images
        function = task_loss(theta, network, latent_point(shift, a_in, estimate), x100[torch.cat([images, judge_images])],
                             torch.cat([labels, judge_labels]),
                             unflatten(theta, torch.cat([nets["base"][:fresh].float(), pool["base"]])))
        function, judged = function[:fresh], function[fresh:]
        young = torch.ones(own, device=device) if args.judge_until is None else (pool["count"] < args.judge_until).float()
        loss = mse + (alpha.flatten() ** 2 * function).mean() + (judged * young).sum() / own
        judged = judged.detach()
        if args.judge_until is not None:  # old states: the estimate as that of the source model in the same state
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                kept = source(alpha_own * pool["y"], t_own, zeros[:own], ones[:own], pool["a"], place, 0 * ones[:own], zeros[:own])
            away = distance(now, clean_estimate(kept.float(), alpha_own * pool["y"], t_own))
            loss = loss + args.weight * (away * (1 - young)).sum() / own
            extra_by_age.index_add_(0, age, away.detach() * (1 - young))
            in_extra.index_add_(0, age, 1 - young)
    # the step of the states: the gradient of a batch of the task's training images at the estimate, through the denoiser to y
    images, labels = group_task_batch(pool["groups"], pool["k"], by_class, BATCH, generator)
    grad, step_loss = diffusion_gradient(bench, shift, now.detach(), pool["a"], unflatten(theta, pool["base"]),
                                         x100[images], labels)
    through, = torch.autograd.grad((now * grad).sum(), y, retain_graph=True)
    with torch.no_grad():
        direction = adam_direction(through, pool)
        pool["total"], answer = running_mean(pool["total"], now.detach(), pool["count"], 0.99)
    if args.ahead:
        has_past = (pool["count"] > args.ahead).float()  # the state --ahead steps back belongs to the same optimization
        behind = distance(estimate[fresh + own:], answer)
        loss = loss + args.weight * (behind * has_past).sum() / has_past.sum().clamp_min(1)
        extra_by_age.index_add_(0, age, behind.detach() * has_past)
        in_extra.index_add_(0, age, has_past)
        history[slot] = pool["y"]
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    for group in optimizer.param_groups:
        group["lr"] = args.lr * min(1.0, step / 500)
    optimizer.step()
    torch._foreach_lerp_(ema_params, params, 1 - min(args.ema, (1 + step) / (10 + step)))

    with torch.no_grad():
        by_age.index_add_(0, age, judged)
        step_by_age.index_add_(0, age, step_loss)
        in_age.index_add_(0, age, torch.ones(own, device=device))
        sums += torch.stack([mse.detach(), function.detach().mean(), judged.mean()])
        pool["y"] -= step_size * direction
        pool["left"] -= 1
        done = pool["left"] <= 0
        new_groups, new_k = draw_group_tasks(own, TRAIN_POOL, generator, device)
        wide, flat = done[:, None, None], done[:, None]
        pool["y"] = torch.where(wide, start, pool["y"])
        pool["a"] = torch.where(wide, nets["z_start"][fresh:].float(), pool["a"])
        pool["base"] = torch.where(flat, nets["base"][fresh:].float(), pool["base"])
        pool["groups"], pool["k"] = torch.where(wide, new_groups, pool["groups"]), torch.where(done, new_k, pool["k"])
        pool["m"], pool["v"] = torch.where(wide, 0.0, pool["m"]), torch.where(wide, 0.0, pool["v"])
        pool["total"] = torch.where(wide, 0.0, pool["total"])
        pool["count"] = torch.where(done, 0.0, pool["count"])
        pool["left"] = torch.where(done, args.episode, pool["left"])

    if step % 200 == 0:
        ages = " / ".join(f"{value:.3f}" for value in (by_age / in_age.clamp_min(1)).tolist())
        step_ages = " / ".join(f"{value:.3f}" for value in (step_by_age / in_age.clamp_min(1)).tolist())
        extra_ages = " / ".join(f"{value:.4f}" for value in (extra_by_age / in_extra.clamp_min(1)).tolist())
        mse_mean, fresh_mean, own_mean = (sums / 200).tolist()
        print(f"step {step}, {(time.time() - began) / 60:.1f} min: output error {mse_mean:.4f}, task loss at the estimate: solutions "
              f"{fresh_mean:.3f}, states {own_mean:.3f}; states by steps made "
              f"{' / '.join(f'from {edge}' for edge in EDGES)}: judge {ages}; step batch {step_ages}; "
              + (f"distance to the answer ahead {extra_ages}; " if args.ahead else "")
              + (f"distance to the source model {extra_ages}; " if args.judge_until is not None else "") +
              f"{200 / (time.time() - interval):.1f} steps per second", flush=True)
        sums.zero_(), by_age.zero_(), step_by_age.zero_(), extra_by_age.zero_(), in_extra.zero_(), in_age.zero_()
        interval = time.time()
        if time.time() - saved > 600:
            save()
            saved = time.time()
save()
print(f"done: {step} fine-tuning steps, {folder / 'checkpoint.pt'}", flush=True)

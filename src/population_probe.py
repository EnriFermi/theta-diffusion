"""The cost of one training example from a population of Hugging Face models for diffusion in Theta's latent space.

For every model in MODELS:
  weights W -> latent vectors z0 = shell(encode(W)) over all windows of 2048 chunks
  -> (optionally) refinement of z0: 10 Adam steps on the weight reconstruction error, as in the refine.ipynb notebook
     of Theta's authors
  -> z_t = sqrt(1 - σ²) z0 + σ ε, σ from SIGMAS
  -> weights decode(shell(z_t)) -> forward and backward pass of the model on a batch of data
  -> gradient with respect to the weights (cut into chunks like the weights) and gradient with respect to z_t through
     the decoder.
Reported: the loss of the original and of the reconstructed models, the cosine of the weight gradient with that of
the original model, seconds and peak GPU memory of every stage.

The decoder runs in parts of CHUNK windows. The gradient with respect to z_t is computed in parts: windows are decoded
independently, so the vector-Jacobian product of the decoder splits over windows exactly and memory does not grow
with the size of the model.

Data (in data/): the CIFAR-10 test batch data/cifar/cifar-10-batches-py/test_batch (downloaded by the other scripts,
see src/tasks.py), and the FineWeb validation shard in GPT-2 tokens data/fineweb10B/fineweb_val_000000.bin
(the Hugging Face dataset kjj0/fineweb10B-gpt2). The four models and Theta-200M are taken from the Hugging Face Hub.

    python src/population_probe.py [--bf16] [--refine] [--models ...]   # about 6 minutes for the four models on an H100
Output: results/population_probe[_bf16][_refine].json and a log on the standard output.
"""
import argparse
import json
import math
import pickle
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import transformers
from torch.func import functional_call
from theta import WeightSpacePipeline
from theta.lape import layer_string

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
LATENT = 128
RADIUS = LATENT ** 0.5
WINDOW = 2048
CHUNK = 16          # windows in one part of a decoder pass
SIGMAS = (0.0, 0.1, 0.3)
NOISE_DRAWS = 3     # independent draws of ε per noise level, for the spread of the loss
TEXT_BATCH = (16, 256)  # sequences × tokens in a batch for the language models
IMAGE_BATCH = 32

MODELS = {
    "google/bert_uncased_L-2_H-128_A-2": "masked",  # the same as prajjwal1/bert-tiny, but with a complete configuration
    "EleutherAI/pythia-14m": "causal",
    "distilbert/distilgpt2": "causal",
    "aaraki/vit-base-patch16-224-in21k-finetuned-cifar10": "image",
}


def shell(z):
    return RADIUS * F.normalize(z, dim=-1)


def seconds(fn):
    torch.cuda.synchronize()
    start = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return out, time.perf_counter() - start


def peak_gb(fn):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    out, sec = seconds(fn)
    return out, sec, (torch.cuda.max_memory_allocated() - base) / 2 ** 30


# ---------- data ----------

def fineweb_texts(n_tokens=600_000):
    """Raw text from the FineWeb validation shard: the file holds GPT-2 token ids, which are decoded back to text."""
    raw = np.fromfile(DATA / "fineweb10B/fineweb_val_000000.bin", dtype=np.uint16, offset=1024, count=n_tokens)
    gpt2 = transformers.AutoTokenizer.from_pretrained("distilbert/distilgpt2")
    docs = np.split(raw, np.where(raw == 50256)[0])
    return [gpt2.decode(d[1:]) for d in docs if len(d) > 64]


def text_batch(tokenizer, texts, kind, generator):
    rows, length = TEXT_BATCH
    ids = []
    for text in texts:
        ids += tokenizer(text, add_special_tokens=False)["input_ids"]
        ids.append(tokenizer.sep_token_id if kind == "masked" else tokenizer.eos_token_id)
        if len(ids) >= rows * length:
            break
    ids = torch.tensor(ids[: rows * length]).view(rows, length)
    if kind == "causal":
        return {"input_ids": ids, "labels": ids}
    # Masking as in BERT training: 15 % of positions are predicted, 80 % of them are replaced with [MASK].
    chosen = torch.rand(ids.shape, generator=generator) < 0.15
    labels = torch.where(chosen, ids, -100)
    masked = ids.clone()
    masked[chosen & (torch.rand(ids.shape, generator=generator) < 0.8)] = tokenizer.mask_token_id
    return {"input_ids": masked, "labels": labels}


def cifar10_batch(processor):
    data = pickle.load(open(DATA / "cifar/cifar-10-batches-py/test_batch", "rb"), encoding="bytes")
    x = torch.tensor(data[b"data"][:IMAGE_BATCH]).float().div(255).view(-1, 3, 32, 32)
    x = F.interpolate(x, size=processor.size["height"], mode="bilinear", align_corners=False)
    mean, std = torch.tensor(processor.image_mean).view(1, 3, 1, 1), torch.tensor(processor.image_std).view(1, 3, 1, 1)
    return {"pixel_values": (x - mean) / std, "labels": torch.tensor(data[b"labels"][:IMAGE_BATCH])}


def load_task(name, kind, texts, generator):
    if kind == "image":
        model = transformers.AutoModelForImageClassification.from_pretrained(name)
        batch = cifar10_batch(transformers.AutoImageProcessor.from_pretrained(name))
    else:
        cls = transformers.AutoModelForCausalLM if kind == "causal" else transformers.AutoModelForMaskedLM
        model, info = cls.from_pretrained(name, output_loading_info=True)
        if info["missing_keys"]:
            print(f"  warning: the checkpoint lacks the weights {info['missing_keys']}, they are random")
        batch = text_batch(transformers.AutoTokenizer.from_pretrained(name), texts, kind, generator)
    return model.cuda().eval(), {k: v.cuda() for k, v in batch.items()}


def model_loss(model, weights, batch):
    return functional_call(model, weights, args=(), kwargs=batch).loss


# ---------- Theta on the whole model ----------

def theta_layout(pipeline, state):
    """Theta windows of the model and the table "weight index -> place in the flat array of chunks"."""
    windows = pipeline.prepare_state(state)
    tokens = torch.stack([w.tokens for w in windows]).cuda()
    mask = torch.stack([w.mask for w in windows]).cuda()
    positions = torch.stack([w.pos for w in windows]).cuda()
    signals = {name: torch.stack([w.signals[name] for w in windows]).cuda() for name in windows[0].signals}

    # Number the weights and cut the numbers with the same tokenizer. A number is split into two parts so that each
    # is exact in float32 (the tokenizer casts weights to float32, which holds integers exactly only up to 2^24).
    numbered_hi, numbered_lo, shapes, start = {}, {}, {}, 0
    for name, value in state.items():
        number = torch.arange(start, start + value.numel(), dtype=torch.int64).reshape(value.shape)
        numbered_hi[name], numbered_lo[name] = (number // 4096).float(), (number % 4096).float()
        shapes[name] = (start, start + value.numel(), tuple(value.shape))
        start += value.numel()
    hi, real, _ = pipeline.tokenizer.tokenize(numbered_hi)
    lo = pipeline.tokenizer.tokenize(numbered_lo)[0]
    numbers = hi[real].long() * 4096 + lo[real].long()
    place = torch.empty(start, dtype=torch.long)
    place[numbers] = real.flatten().nonzero().squeeze(1)
    return {"tokens": tokens, "mask": mask, "positions": positions, "signals": signals,
            "place": place.cuda(), "shapes": shapes, "weights": start}


def conditions(autoencoder, part, signals):
    used = {name: signals[name] for name in autoencoder._signal_names(part)}
    batch = next(iter(used.values())).shape[0]
    return autoencoder._conditions(part, autoencoder._prepare_signals(used, part, batch))


def chunks(layout):
    n = layout["tokens"].shape[0]
    return [slice(a, min(a + CHUNK, n)) for a in range(0, n, CHUNK)]


@torch.no_grad()
def encode(autoencoder, layout, amp):
    out = []
    for s in chunks(layout):
        with torch.autocast("cuda", torch.bfloat16, enabled=amp):
            h = autoencoder.encoder(layout["tokens"][s], layout["positions"][s],
                                    conditions(autoencoder, "encoder", {k: v[s] for k, v in layout["signals"].items()}))
            out.append(autoencoder.sampler(h).float())
    return torch.cat(out)


def decode_chunk(autoencoder, layout, s, z, amp):
    with torch.autocast("cuda", torch.bfloat16, enabled=amp):
        return autoencoder.decoder(z, layout["positions"][s],
                                   conditions(autoencoder, "decoder", {k: v[s] for k, v in layout["signals"].items()})).float()


@torch.no_grad()
def decode(autoencoder, layout, z, amp):
    """z [windows, 2048, 128] -> dictionary of model weights (z is decoded as is, not projected onto the sphere)."""
    flat = torch.cat([decode_chunk(autoencoder, layout, s, z[s], amp) for s in chunks(layout)]).flatten()[layout["place"]]
    return {name: flat[a:b].view(shape) for name, (a, b, shape) in layout["shapes"].items()}


def latent_gradient(autoencoder, layout, z_t, weight_grads, amp):
    """Gradient of the loss with respect to z_t through decode(shell(z_t)): in parts, the weight gradient times the
    Jacobian of the decoder."""
    flat = torch.zeros(layout["tokens"].numel(), device="cuda")
    flat[layout["place"]] = torch.cat([weight_grads[name].flatten() for name in layout["shapes"]])
    flat = flat.view_as(layout["tokens"])
    out = torch.empty_like(z_t)
    for s in chunks(layout):
        z = z_t[s].detach().requires_grad_()
        decode_chunk(autoencoder, layout, s, shell(z), amp).backward(flat[s])
        out[s] = z.grad
    return out


def refine(autoencoder, layout, z0, amp, steps=10, lr=0.05):
    """Refinement of the latent vectors as in refine.ipynb of Theta's authors: Adam on the relative reconstruction error
    of the window's weights. The difference: shell(z) is decoded, as in the data of our diffusion."""
    out = torch.empty_like(z0)
    for s in chunks(layout):
        z = z0[s].clone().requires_grad_()
        opt = torch.optim.Adam([z], lr=lr)
        target, mask = layout["tokens"][s], layout["mask"][s]
        for _ in range(steps):
            decoded = decode_chunk(autoencoder, layout, s, shell(z), amp)
            error = ((decoded - target) ** 2 * mask).sum((1, 2)) / ((target ** 2) * mask).sum((1, 2))
            opt.zero_grad()
            error.sum().backward()
            opt.step()
        out[s] = shell(z.detach())
    return out


def weight_gradient(model, weights, batch):
    leaves = {name: w.detach().requires_grad_() for name, w in weights.items()}
    loss = model_loss(model, leaves, batch)
    loss.backward()
    return loss.item(), {name: w.grad for name, w in leaves.items()}


def cosine(a, b):
    x = torch.cat([v.flatten() for v in a.values()])
    y = torch.cat([b[name].flatten() for name in a])
    return F.cosine_similarity(x, y, dim=0).item()


def relative_error(weights, original):
    num = sum(((weights[n] - original[n]) ** 2).sum() for n in original)
    den = sum((original[n] ** 2).sum() for n in original)
    return (num / den).sqrt().item()


def probe(pipeline, name, kind, texts, amp, do_refine):
    generator = torch.Generator().manual_seed(0)
    model, batch = load_task(name, kind, texts, generator)
    # The weights Theta sees: floating-point tensors of the state dict, tied (shared) tensors once.
    state, seen = {}, set()
    for key, value in model.state_dict().items():
        if value.is_floating_point() and value.numel() and value.data_ptr() not in seen:
            seen.add(value.data_ptr())
            state[key] = value.detach()
    strings = {layer_string(k, tuple(v.shape)) for k, v in state.items()}
    found = sum(s in pipeline.lape_resolver.store.index for s in strings)
    row = {"model": name, "kind": kind, "parameters": sum(v.numel() for v in state.values()),
           "tensors": len(state), "lape_found": found}
    print(f"\n{name}: {row['parameters'] / 1e6:.2f} million weights, {len(state)} tensors, "
          f"tensor description vectors in the store: {found} of {len(strings)}")
    if found < len(strings):
        row["lape_missing"] = sorted(s for s in strings if s not in pipeline.lape_resolver.store.index)[:20]
        print("  not found:", row["lape_missing"][:5])
        return row

    cpu_state = {k: v.cpu() for k, v in state.items()}
    layout, sec = seconds(lambda: theta_layout(pipeline, cpu_state))
    windows = layout["tokens"].shape[0]
    row.update(windows=windows, chunks_real=int(layout["mask"].any(-1).sum()), layout_seconds=sec)
    print(f"  windows of {WINDOW} chunks: {windows}, real chunks: {row['chunks_real']}, layout {sec:.1f} s (CPU)")
    autoencoder = pipeline.model.autoencoder

    original = {k: v.float() for k, v in state.items()}
    loss0, grad0 = weight_gradient(model, original, batch)
    (_, _), sec = seconds(lambda: weight_gradient(model, original, batch))
    row.update(loss_original=loss0, model_step_seconds=sec)
    print(f"  original model: loss {loss0:.4f}, forward and backward pass {sec * 1e3:.1f} ms")

    z_enc, sec = seconds(lambda: encode(autoencoder, layout, amp))
    row["encode_seconds"] = sec
    z0 = shell(z_enc)
    for label, z in (("encode_decode", z_enc), ("encode_shell_decode", z0)):
        weights = decode(autoencoder, layout, z, amp)
        loss, grad = weight_gradient(model, weights, batch)
        row[label] = {"loss": loss, "weight_error": relative_error(weights, original), "grad_cosine": cosine(grad, grad0)}
    print(f"  encoding {sec:.2f} s; reconstruction without projection onto the sphere: "
          f"loss {row['encode_decode']['loss']:.4f}, relative weight error {row['encode_decode']['weight_error']:.3f}; "
          f"with projection: loss {row['encode_shell_decode']['loss']:.4f}, "
          f"error {row['encode_shell_decode']['weight_error']:.3f}")

    if do_refine:
        z0, sec, mem = peak_gb(lambda: refine(autoencoder, layout, z0, amp))
        weights = decode(autoencoder, layout, z0, amp)
        loss, grad = weight_gradient(model, weights, batch)
        row["refined"] = {"loss": loss, "weight_error": relative_error(weights, original), "grad_cosine": cosine(grad, grad0),
                          "seconds": sec, "peak_gb": mem}
        print(f"  refinement by 10 Adam steps: {sec:.1f} s, {mem:.1f} GB; loss {loss:.4f}, "
              f"weight error {row['refined']['weight_error']:.3f}")

    noise = torch.Generator(device="cuda").manual_seed(1)
    row["sigmas"] = {}
    for sigma in SIGMAS:
        losses, errors, cosines = [], [], []
        for draw in range(NOISE_DRAWS if sigma > 0 else 1):
            z_t = math.sqrt(1 - sigma ** 2) * z0 + sigma * torch.randn(z0.shape, device="cuda", generator=noise)
            weights = decode(autoencoder, layout, shell(z_t), amp)
            loss, grad = weight_gradient(model, weights, batch)
            losses.append(loss)
            errors.append(relative_error(weights, original))
            cosines.append(cosine(grad, grad0))
        # The cost of one training example at the last z_t: the three stages separately, each after a warm-up.
        weights, t_decode, m_decode = peak_gb(lambda: decode(autoencoder, layout, shell(z_t), amp))
        (_, grad), t_model, m_model = peak_gb(lambda: weight_gradient(model, weights, batch))
        _, t_latent, m_latent = peak_gb(lambda: latent_gradient(autoencoder, layout, z_t, grad, amp))
        row["sigmas"][str(sigma)] = {"loss": losses, "weight_error": errors, "grad_cosine": cosines,
                                     "decode_seconds": t_decode, "model_seconds": t_model, "latent_grad_seconds": t_latent,
                                     "decode_gb": m_decode, "model_gb": m_model, "latent_grad_gb": m_latent}
        print(f"  σ = {sigma}: loss {np.mean(losses):.4f} (from {min(losses):.4f} to {max(losses):.4f}), "
              f"weight error {np.mean(errors):.3f}, gradient cosine with the original {np.mean(cosines):.3f}; "
              f"decoding {t_decode * 1e3:.0f} ms / {m_decode:.2f} GB, "
              f"model pass {t_model * 1e3:.0f} ms / {m_model:.2f} GB, "
              f"latent gradient {t_latent * 1e3:.0f} ms / {m_latent:.2f} GB")
    del model, layout
    torch.cuda.empty_cache()
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bf16", action="store_true", help="Theta's encoder and decoder in bf16 instead of float32")
    parser.add_argument("--refine", action="store_true",
                        help="refine the latent vectors by 10 Adam steps before adding noise")
    parser.add_argument("--models", nargs="*", default=list(MODELS))
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    pipeline = WeightSpacePipeline.from_pretrained("weightspacelabs/theta-200M").to("cuda")
    pipeline.model.requires_grad_(False)
    print(f"Theta-200M loaded; GPU {torch.cuda.get_device_name()}, decoder in {'bf16' if args.bf16 else 'float32 (TF32)'}")
    texts = fineweb_texts()
    rows = [probe(pipeline, name, MODELS[name], texts, args.bf16, args.refine) for name in args.models]
    out = ROOT / "results" / f"population_probe{'_bf16' if args.bf16 else ''}{'_refine' if args.refine else ''}.json"
    json.dump(rows, open(out, "w"), indent=1)
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()

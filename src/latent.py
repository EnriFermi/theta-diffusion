"""Theta as a differentiable map "latent vectors -> weights" for a batch of networks of one architecture.

Theta's tokenizer cuts a network into chunks of 256 weights; every chunk has a latent vector of 128 numbers.
Everything here works on whole batches, with a leading axis "network in the batch".
"""
import torch
import torch.nn.functional as F
from theta import WeightSpacePipeline

LATENT = 128
RADIUS = LATENT ** 0.5  # the norm of a sample of Theta's prior, per chunk


def shell(z):
    """Every latent vector rescaled to the norm of a sample of the prior, as in Theta's notebook."""
    return RADIUS * F.normalize(z, dim=-1)


def load_theta(network, backbone="theta-200M", device="cuda"):
    """Theta and all it needs to know about the architecture of `network`: chunk positions, conditions, and the table
    "weight -> place in the chunks"."""
    pipeline = WeightSpacePipeline.from_pretrained(f"weightspacelabs/{backbone}").to(device)
    pipeline.model.requires_grad_(False)
    autoencoder = pipeline.model.autoencoder
    state = {name: value.detach().cpu() for name, value in network.state_dict().items()}

    # A network of up to 2,048 chunks is one window without padding, as in Theta's notebook. A longer network is cut
    # into windows of 2,048 chunks (the last one padded), and the autoencoder treats every window on its own, as in
    # pipeline.decode.
    windows = pipeline.prepare_state(state)
    n = int(windows[0].mask.any(dim=-1).sum()) if len(windows) == 1 else len(windows[0].pos)
    positions = torch.stack([window.pos[:n] for window in windows]).to(device)  # [windows, chunks per window, 3]
    signals = {name: torch.stack([window.signals[name][:n] for window in windows]).to(device) for name in windows[0].signals}
    conditions = {}
    for part in ("encoder", "decoder"):
        used = {name: signals[name] for name in autoencoder._signal_names(part)}
        conditions[part] = autoencoder._conditions(part, autoencoder._prepare_signals(used, part, len(windows)))

    # The table "weight -> place in the chunks": number every weight and cut the numbers with the same tokenizer.
    numbered, shapes, start = {}, {}, 0
    for name, value in state.items():
        numbered[name] = torch.arange(start, start + value.numel(), dtype=torch.float32).reshape(value.shape)
        shapes[name] = (start, start + value.numel(), tuple(value.shape))
        start += value.numel()
    tokens, mask, _ = pipeline.tokenizer.tokenize(numbered)
    place = torch.empty(start, dtype=torch.long)
    place[tokens[mask].long()] = mask.flatten().nonzero().squeeze(1)

    return {
        "autoencoder": autoencoder, "positions": positions, "conditions": conditions, "lape": signals["lape"],
        "place": place.to(device), "shapes": shapes, "tokens": n * len(windows), "windows": len(windows), "weights": start,
    }


def _expand(theta, part, batch):
    """Positions and conditions for `batch` networks: [networks * windows, chunks per window, ...]; the windows of one
    network are consecutive."""
    many = lambda value: value.expand(batch, *value.shape).flatten(0, 1)
    conditions = {target: [many(c) for c in items] for target, items in theta["conditions"][part].items()}
    return many(theta["positions"]), conditions


def decode(theta, z):
    """z [networks, chunks, 128] -> dictionary of weights with a leading axis of networks; differentiable in z."""
    positions, conditions = _expand(theta, "decoder", z.shape[0])
    tokens = theta["autoencoder"].decoder(z.reshape(len(positions), -1, z.shape[-1]), positions, conditions)
    flat = tokens.reshape(z.shape[0], -1)[:, theta["place"]].float()
    return {name: flat[:, a:b].reshape(z.shape[0], *shape) for name, (a, b, shape) in theta["shapes"].items()}


@torch.no_grad()
def encode(theta, weights):
    """Dictionary of weights with a leading axis of networks -> posterior means z [networks, chunks, 128]."""
    flat = torch.cat([weights[name].flatten(1) for name in theta["shapes"]], dim=1)
    tokens = flat.new_zeros(flat.shape[0], theta["tokens"] * 256)
    tokens[:, theta["place"]] = flat
    positions, conditions = _expand(theta, "encoder", flat.shape[0])
    autoencoder = theta["autoencoder"]
    z = autoencoder.sampler(autoencoder.encoder(tokens.view(len(positions), -1, 256), positions, conditions))
    return z.reshape(flat.shape[0], -1, z.shape[-1])

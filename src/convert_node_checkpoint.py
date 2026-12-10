"""How the released 300M checkpoint was made from the raw checkpoint of its training run.

The 300M denoiser was trained by an earlier revision of train_node.py whose denoiser had three inputs per chunk (x_t,
the task gradient, the anchors a). The current Denoiser has a fourth input, the point at which the gradient was
computed. Zero columns are appended to the input layer for it, so the function of the network does not change. Only
the exponential moving average of the weights, the shift statistics m, d and the settings are kept.

    python src/convert_node_checkpoint.py <raw checkpoint> runs/node_26295/checkpoint.pt
"""
import argparse

import torch

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("raw", help="raw checkpoint of the training run")
parser.add_argument("out", help="where to write the converted checkpoint")
args = parser.parse_args()
state = torch.load(args.raw, map_location="cpu")
ema = dict(state["ema"])
weight = ema["inputs.weight"]
ema["inputs.weight"] = torch.cat([weight, torch.zeros(weight.shape[0], 512 - weight.shape[1], dtype=weight.dtype)], dim=1)
torch.save({"ema": ema, "shift": state["shift"], "size": state["size"], "step": state["step"], "hours": state["hours"],
            "args": state["args"]}, args.out)
print("input layer:", tuple(weight.shape), "->", tuple(ema["inputs.weight"].shape))

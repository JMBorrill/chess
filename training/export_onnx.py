"""Export a checkpoint to the ONNX file the browser loads.

    python export_onnx.py out/josh.pt ../public/models/josh-policy.onnx
"""
import sys

import torch

from encoding import PLANES
from model import JoshNet


def main(ckpt: str, out: str) -> None:
    ck = torch.load(ckpt, map_location="cpu")
    net = JoshNet(**ck["arch"])
    net.load_state_dict(ck["state"])
    net.eval()
    dummy = torch.zeros(1, PLANES, 8, 8)
    torch.onnx.export(
        net,
        dummy,
        out,
        input_names=["planes"],
        output_names=["policy"],
        dynamic_axes={"planes": {0: "batch"}, "policy": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

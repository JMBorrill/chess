"""Export a checkpoint to the ONNX file the browser loads, optionally optimised
and quantised, verifying the result against PyTorch on held-out positions.

    python export_onnx.py out/ft_s_lr3e4.best.pt ../public/models/josh-policy.onnx \
        --optimize --verify data/cache/josh/test.npz --report reports/export.json

--optimize: ORT "basic" graph optimisations only (constant folding, Conv+BN
fusion...). These stay portable to onnxruntime-web; higher levels can emit
CPU-specific fused ops. Then tries dynamic int8 quantisation and keeps it only
if top-1 agreement with fp32 >= --min-agreement on the verification set.
"""
import argparse
import json
import os
import pathlib
import shutil
import tempfile
import time

import numpy as np
import torch

from encoding import PLANES
from model import JoshNet


def export_fp32(ckpt: str, path: str) -> JoshNet:
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    net = JoshNet(**ck["arch"])
    net.load_state_dict(ck["state"])
    net.eval()
    torch.onnx.export(
        net, torch.zeros(1, PLANES, 8, 8), path,
        input_names=["planes"], output_names=["policy"],
        dynamic_axes={"planes": {0: "batch"}, "policy": {0: "batch"}},
        opset_version=17, dynamo=False, do_constant_folding=True,
    )
    return net


def ort_logits(path: str, x: np.ndarray) -> tuple[np.ndarray, float]:
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    out = []
    t = time.perf_counter()
    for i in range(0, len(x), 256):
        out.append(s.run(None, {"planes": x[i:i + 256]})[0])
    batched = time.perf_counter() - t
    # single-position latency, as in the app
    t = time.perf_counter()
    for i in range(200):
        s.run(None, {"planes": x[i:i + 1]})
    single_ms = (time.perf_counter() - t) / 200 * 1000
    return np.concatenate(out), single_ms


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("out")
    ap.add_argument("--optimize", action="store_true")
    ap.add_argument("--verify", help="npz from preprocess.py")
    ap.add_argument("--verify-limit", type=int, default=4000)
    ap.add_argument("--min-agreement", type=float, default=0.99)
    ap.add_argument("--report")
    a = ap.parse_args()
    tmp = pathlib.Path(tempfile.mkdtemp())
    fp32 = str(tmp / "fp32.onnx")
    net = export_fp32(a.ckpt, fp32)
    candidates = {"fp32": fp32}

    if a.optimize:
        import onnxruntime as ort
        from onnxruntime.quantization import QuantType, quantize_dynamic

        opt = str(tmp / "opt.onnx")
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        so.optimized_model_filepath = opt
        ort.InferenceSession(fp32, so, providers=["CPUExecutionProvider"])
        candidates["fp32_opt"] = opt
        q = str(tmp / "int8.onnx")
        try:
            quantize_dynamic(opt, q, weight_type=QuantType.QUInt8)
            candidates["int8"] = q
        except Exception as e:  # noqa: BLE001
            print(f"quantisation failed, skipping: {e}")

    report: dict = {"ckpt": a.ckpt, "variants": {}}
    chosen = "fp32_opt" if "fp32_opt" in candidates else "fp32"
    if a.verify:
        d = np.load(a.verify)
        n = min(a.verify_limit, len(d["y"]))
        x = np.unpackbits(d["x"][:n], axis=1).astype(np.float32).reshape(-1, PLANES, 8, 8)
        y = d["y"][:n].astype(np.int64)
        off, legal = d["offsets"], d["legal"]
        mask = np.zeros((n, 4096), bool)
        for i in range(n):
            mask[i, legal[off[i]:off[i + 1]]] = True
        with torch.no_grad():
            ref = net(torch.from_numpy(x)).numpy()
        ref_top = np.where(mask, ref, -1e9).argmax(1)
        for name, path in candidates.items():
            lg, single_ms = ort_logits(path, x)
            top = np.where(mask, lg, -1e9).argmax(1)
            report["variants"][name] = {
                "bytes": os.path.getsize(path),
                "max_abs_diff_vs_torch": float(np.abs(lg - ref).max()),
                "top1_agreement_vs_torch": float((top == ref_top).mean()),
                "top1_accuracy": float((top == y).mean()),
                "single_position_ms_cpu1thread": single_ms,
            }
            print(name, json.dumps(report["variants"][name]))
        v = report["variants"]
        if "int8" in v and v["int8"]["top1_agreement_vs_torch"] >= a.min_agreement:
            chosen = "int8"
        if v[chosen]["top1_agreement_vs_torch"] < a.min_agreement:
            raise SystemExit(f"{chosen} disagrees with PyTorch too often: {v[chosen]}")
    shutil.copy(candidates[chosen], a.out)
    report["chosen"] = chosen
    report["bytes"] = os.path.getsize(a.out)
    print(f"wrote {a.out} ({chosen}, {report['bytes']} bytes)")
    if a.report:
        pathlib.Path(a.report).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()

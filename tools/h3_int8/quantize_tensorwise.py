#!/usr/bin/env python
"""Quantize a MiniMax H3 diffusion checkpoint to comfy-native INT8 (weight-only).

Produces a checkpoint in the same format comfy itself round-trips
(`int8_tensorwise`): each selected Linear weight is stored as
  <layer>.weight        int8    [out, in]
  <layer>.weight_scale  float32 [out, 1]   (per-output-channel, dequant = q * scale)
  <layer>.comfy_quant   uint8   (scalar JSON: {"format": "int8_tensorwise"})
Everything else is copied through unchanged (bf16/f32).

The default layer policy mirrors the official Comfy-Org/MiniMax-H3
`*_int8_convrot` builds: 250 transformer linears quantized; the sensitive
tensors (condition_proj, audio_patch_proj, final_layer, token_refiner, all
norms/biases/embeddings) stay in bf16. Pass --reference-header to reuse the
exact layer list from an official int8 build's safetensors header.

Note on convrot: official builds additionally apply a ConvRot (rotational
outlier suppression) transform before quantization. That transform is
baked into the stored weights and inverted inside comfy_kitchen's int8
kernel via the "convrot" flag. Reproducing it outside MiniMax's tooling is
error-prone, so this script emits the *plain* int8_tensorwise variant
(convrot=False), which loads and runs on the same comfy path — identical
memory footprint, slightly less outlier headroom.

macOS / MPS: load with native "Load Diffusion Model". Install
ComfyUI-AppleSilicon-FP8 so MPS can run the int8 weight-only path (and get
the Metal int8 kernels on M5).
"""

import argparse
import json
import struct
import sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def load_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n))


def reference_layers(header):
    """Layer names (without .weight) that an official int8 build stores as I8."""
    return {
        k[: -len(".weight")]
        for k, v in header.items()
        if k.endswith(".weight") and v["dtype"] == "I8"
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("input", help="bf16 H3 checkpoint (.safetensors)")
    ap.add_argument("output", help="int8 output path (.safetensors)")
    ap.add_argument("--reference-header", default=None,
                    help="optional safetensors file whose header defines the "
                         "quantized-layer set (e.g. an official *_int8_convrot build)")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = ap.parse_args()

    src = safe_open(args.input, framework="pt", device="cpu")
    header = load_header(args.input)

    if args.reference_header:
        q_layers = reference_layers(load_header(args.reference_header))
    else:
        # Conservative fallback: quantize 2D Linear-ish weights, keep anything
        # that looks like an embedding/norm/table/projection-head in bf16.
        q_layers = set()
        for k, v in header.items():
            if k.endswith(".weight") and len(v["shape"]) == 2:
                base = k[: -len(".weight")]
                if not any(s in base for s in ("norm", "embed", "emb", "table", "final_layer", "condition", "token_refiner", "patch_proj")):
                    q_layers.add(base)

    present = {k[: -len(".weight")] for k in header if k.endswith(".weight") and len(header[k]["shape"]) == 2}
    todo = sorted(q_layers & present)
    print(f"quantizing {len(todo)} of {len(present)} 2D weights "
          f"({len(q_layers - present)} reference layers absent from input)", flush=True)
    print(f"{len(header) - 1} tensors to process", flush=True)

    dev = torch.device(args.device)
    out = {}
    quant_bytes = 0
    total_bytes = 0
    for i, key in enumerate(sorted(k for k in header.keys() if k != "__metadata__")):
        t = src.get_tensor(key)
        base = key[: -len(".weight")] if key.endswith(".weight") else None
        if base in q_layers:
            w = t.to(dev, torch.float32)
            scale = (w.abs().amax(dim=1, keepdim=True) / 127.0).clamp_min(1e-12)
            q = torch.round(w / scale).clamp_(-127, 127).to(torch.int8).cpu()
            out[key] = q
            out[f"{base}.weight_scale"] = scale.to(torch.float32).cpu()
            out[f"{base}.comfy_quant"] = torch.tensor(
                list(json.dumps({"format": "int8_tensorwise"}).encode("utf-8")),
                dtype=torch.uint8,
            )
            quant_bytes += q.numel()
            del w, scale, q
        else:
            out[key] = t.contiguous()
        total_bytes += out[key].numel() * out[key].element_size()
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(header)} tensors", flush=True)

    meta = dict(header.get("__metadata__", {}) or {})
    meta.update({
        "quantization": "comfy int8_tensorwise weight-only (per-output-channel scale)",
        "quantizer": "tools/h3_int8/quantize_tensorwise.py",
        "source_checkpoint": args.input.split("/")[-1],
    })
    save_file(out, args.output, metadata=meta)
    gb = lambda b: b / 1e9
    print(f"done: {gb(total_bytes):.2f} GB total, {gb(quant_bytes):.2f} GB int8 "
          f"-> {args.output}", flush=True)


if __name__ == "__main__":
    sys.exit(main())

# H3 INT8 on macOS (Apple Silicon / MPS)

Quantize a MiniMax H3 diffusion checkpoint to ComfyUI's native
`int8_tensorwise` weight-only format and run it on Apple Silicon.

## Why INT8

The bf16 H3 checkpoints are ~40 GB; `int8_tensorwise` halves that to
~21 GB without a separate loader, custom ops, or GGUF conversion. Weights
are stored int8 with a per-output-channel float32 scale
(`<layer>.weight_scale`), sensitive tensors (condition projections, final
layers, token_refiner, all norms/biases) stay bf16. ComfyUI auto-detects
the format at load (`detect_layer_quantization` → mixed-precision ops);
no custom loader node needed. Official H3 int8 builds use this same
scheme, plus a ConvRot rotation (see note at the end).

## Quantize

```bash
python tools/h3_int8/quantize_tensorwise.py \
    <bf16_checkpoint.safetensors> \
    <output_int8.safetensors> \
    --reference-header <optional official *_int8_convrot.safetensors>
```

The layer policy can mirror an official build's header exactly (250 of 264
2D weights quantized for MiniMax H3 ref2va) so the output matches what
Comfy-Org ships, minus ConvRot.

## Run on macOS

1. **ComfyUI 0.30.0+** (H3 native support; this was verified on 0.47.0).
2. Install [ComfyUI-AppleSilicon-FP8](https://github.com/pawel-mazurkiewicz/ComfyUI-AppleSilicon-FP8):
   MPS has no native int8 matmul, this node patches it. On M5 it also
   builds bit-exact Metal int8 kernels automatically (needs Xcode CLT +
   `ninja`; the startup line prints `capabilities: ... matrix_units(M5+)=yes, ninja=yes`
   when they can engage).
3. Load with the native **Load Diffusion Model** node (`weight_dtype`
   default). For 8-step/4-step turbo checkpoints merged from the turbo
   LoRA, use the matching turbo sampler node
   ([ComfyUI-MiniMax-H3-Turbo](https://github.com/larryvrh/ComfyUI-MiniMax-H3-Turbo));
   these checkpoints replace the timestep embedding input (adaln_proj
   input dim 8 instead of 2688).
4. Text encoder / VAEs: official `qwen3vl_32b_minimax_h3_*` TE and
   `minimax_h3_*_vae` files from [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3);
   int8_convrot variants exist for both and load through the same path.

## Verified (M5 Max, 128 GB, macOS 27.3, torch 2.15, ComfyUI 0.47.0)

- 40 GB bf16 → **20.92 GB** int8 (19.31 GB int8 weights).
- `load_diffusion_model` builds 250 `TensorWiseINT8Layout` modules,
  loads to MPS; `model_config.quant_config` set automatically.
- Quantized linear runs on MPS through the AppleSilicon-FP8 path
  ([32,5376] → [32,21504], bf16 out).
- Server boots clean; ASFP8 reports full M5 kernel capability.

## ConvRot note

Official builds quantize in a rotated basis (ConvRot, groupsize 256) for
outlier suppression; the rotation is baked into the stored weights and
inverted inside comfy_kitchen's `int8_linear` kernel (`convrot=True`).
The installed comfy-kitchen backend exposes the runtime ops
(`dequantize_int8_convrot_weight`, `rotate_int8_convrot_weight`) and its
capability list includes `quantize_int8_convrot_weight`, but it is not
yet exposed at the Python top level. Until it is, this tool emits the
plain `int8_tensorwise` variant: same memory footprint and speed path,
slightly less outlier headroom than official convrot builds.

## Verified end-to-end generation

`example_ref2va_i2v_workflow.json` (API format) ran a full ref2va
generation on this machine: nvfp4_awq text encoder + the int8 diffusion
model (8 turbo steps, res_multistep + simple scheduler, MiniMaxH3SigmaShift
12/3) + both VAEs -> h264 mp4 with generated audio, 608x352, 124 frames
(~5 s @ 24 fps). First run incl. model load ~4 min; warm-cache rerun ~2 min
on M5 Max.

Notes for API-format prompts on 0.47.0: top-level Autogrow inputs
(`ref_image_0` on MiniMaxH3ReferenceToVideo) do not reconstruct into the
execute dict — use MiniMaxH3ImageToVideo's `first_frame` instead. Required
DynamicCombo inputs must be passed flat (`"format": "auto"` on SaveVideo).

## Batch generation

`batch_ref2va.py` loops a folder of (image, prompt) pairs — `abc-time1.png`
+ `abc-time1.txt`, `abc-time2.png` + `abc-time2.txt`, ... — and writes
`<stem>.mp4` for each:

```bash
python tools/h3_int8/batch_ref2va.py <folder>            # 608x352, 124 frames, 8 steps
python tools/h3_int8/batch_ref2va.py <folder> --length 248 --height 768 --width 1344
```

Images without a matching `.txt` are reported and skipped (`--allow-empty`
to include them with a generic prompt). Existing outputs are skipped on
re-run (resume); `--force` regenerates. Seeds default to a stable hash of
the file stem, so re-runs reproduce. The script starts a ComfyUI server
from this checkout when none is reachable on `--port` (default 8191) and
stops it on exit; a running server is reused and left alone.

`--prompt "xxx"` prepends a shared prefix to every pair's prompt; the final
text is `xxx` + a newline + the pair's `.txt` content (or just `xxx` for
`--allow-empty` pairs without a txt).

```bash
python tools/h3_int8/batch_ref2va.py <folder> --prompt "High quality, cinematic."
```

The script tolerates input-method artifacts on the command line: an
em/en/fullwidth dash instead of `--` (—prompt), curly quotes around a
value (`--prompt “A real shot”`), straight-quote values that arrive
pre-split (`"A` + `real` + `shot"`), and a single-dash long option
(`-prompt`), so `—prompt “A real shot”` parses the same as
`--prompt "A real shot"`.

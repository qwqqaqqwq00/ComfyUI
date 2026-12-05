#!/usr/bin/env python
"""Batch ref2va/i2v generation for MiniMax H3 over (image, prompt) pairs.

Scans a folder for image files (png/jpg/jpeg/webp) with a matching
<stem>.txt prompt file — e.g. abc-time1.png + abc-time1.txt — and
generates one video per pair through the ComfyUI API, using the same
INT8 turbo recipe as example_ref2va_i2v_workflow.json.

Usage:
    python tools/h3_int8/batch_ref2va.py <folder> [options]

The image becomes the first-frame keyframe (<Picture 1> in the prompt);
the txt file is the prompt text. Outputs are written next to --out-dir as
<stem>.mp4. Pairs whose output already exists are skipped (resume);
missing prompt txt files are reported and skipped unless --allow-empty.

If no ComfyUI server is reachable at --host/--port, one is started from
--comfy-root (the venv/python and models of this checkout) and stopped on
exit; an already-running server is left alone.
"""

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

IMG_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
IMG_NODE = "6"  # LoadImage node id in example_ref2va_i2v_workflow.json
DEFAULT_WORKFLOW = Path(__file__).with_name("example_ref2va_i2v_workflow.json")


def natural_key(p: Path):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", p.stem)]


def api(base, path, payload=None, timeout=30):
    url = base + path
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def server_up(base):
    try:
        api(base, "/system_stats", timeout=5)
        return True
    except Exception:
        return False


def start_server(root: Path, port: int, log_path: Path):
    py = root / "venv" / "bin" / "python"
    if not py.exists():
        sys.exit(f"error: no venv python at {py} — start a server manually or pass --comfy-root")
    log = open(log_path, "ab")
    proc = subprocess.Popen([str(py), "main.py", "--port", str(port), "--disable-auto-launch"],
                            cwd=str(root), stdout=log, stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{port}"
    for _ in range(120):
        time.sleep(2)
        if proc.poll() is not None:
            sys.exit(f"error: server exited early, see {log_path}")
        if server_up(base):
            return proc
    proc.terminate()
    sys.exit(f"error: server did not become ready in 240 s, see {log_path}")


def collect_pairs(folder: Path):
    imgs = sorted((p for p in folder.iterdir()
                   if p.suffix.lower() in IMG_EXTS and p.is_file()), key=natural_key)
    pairs, missing = [], []
    for img in imgs:
        txt = img.with_suffix(".txt")
        if txt.exists():
            pairs.append((img, txt))
        else:
            missing.append(img.name)
    return pairs, missing


def build_prompt(workflow: dict, img_name: str, text: str, args, seed: int, stem: str):
    wf = json.loads(json.dumps(workflow))  # deep copy
    wf["5"]["inputs"].update(prompt=text, width=args.width, height=args.height,
                             length=args.length, first_frame=[IMG_NODE, 0])
    wf["7"]["inputs"]["noise_seed"] = seed
    wf["8"]["inputs"]["sampler_name"] = args.sampler
    wf["9"]["inputs"].update(steps=args.steps, scheduler=args.scheduler)
    wf["10"]["inputs"].update(shift_video=args.shift_video, shift_audio=args.shift_audio)
    wf["16"]["inputs"]["filename_prefix"] = f"video/{stem}"
    return wf


def normalize_argv(argv):
    # tolerate input-method artifacts: em/en/fullwidth dashes instead of "--",
    # curly or straight quotes around a value (the shell does not strip “...”)
    out = []
    i = 0
    while i < len(argv):
        a = argv[i]
        m = re.match(r"^([-—–－]+)(.*)", a)
        if m and m.group(1) and not m.group(2)[:1].isdigit():
            a = "--" + m.group(2)
        open_curly, close_curly = a.count("\u201c"), a.count("\u201d")
        unclosed = open_curly > close_curly or a.count('"') % 2 == 1
        if unclosed:
            i += 1
            while unclosed and i < len(argv) and argv[i][:1] not in ("-", "\u2014", "\u2013", "\uff0d"):
                a += " " + argv[i]
                open_curly += argv[i].count("\u201c")
                close_curly += argv[i].count("\u201d")
                unclosed = open_curly > close_curly or a.count('"') % 2 == 1
                i += 1
            out.append(a.replace("\u201c", "").replace("\u201d", "").replace('"', ""))
            continue
        elif (open_curly or close_curly or a.count('"')) and a[:1] in ("\u201c", '"') and a[-1:] in ("\u201d", '"'):
            a = a[1:-1]
        out.append(a)
        i += 1
    return out


def run_one(base, wf, out_path: Path, timeout):
    t0 = time.time()
    pid = api(base, "/prompt", {"prompt": wf, "client_id": "batch_ref2va"})["prompt_id"]
    while time.time() - t0 < timeout:
        time.sleep(10)
        hist = api(base, f"/history/{pid}", timeout=15).get(pid)
        if hist is None:
            continue
        st = hist.get("status", {})
        if st.get("status_str") == "error":
            msgs = [m[1].get("exception_message", "")[:300] for m in st.get("messages", [])
                    if m[0] == "execution_error"]
            raise RuntimeError("; ".join(msgs) or "execution error")
        if st.get("completed"):
            out = None
            for node_out in hist.get("outputs", {}).values():
                for v in node_out.values():
                    if isinstance(v, list):
                        for item in v:
                            if isinstance(item, dict) and item.get("filename") and item.get("type") == "output":
                                out = item
            if out is None:
                raise RuntimeError("no output file in history")
            q = urllib.parse.urlencode({k: out[k] for k in ("filename", "subfolder", "type")})
            with urllib.request.urlopen(f"{base}/view?{q}", timeout=60) as r:
                out_path.write_bytes(r.read())
            return time.time() - t0
    raise RuntimeError(f"timed out after {timeout} s")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("folder")
    ap.add_argument("--out-dir", default=None, help="default: same folder as the images")
    ap.add_argument("--comfy-root", default=str(Path(__file__).resolve().parents[2]))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8191)
    ap.add_argument("--workflow", default=str(DEFAULT_WORKFLOW))
    ap.add_argument("--width", type=int, default=608)
    ap.add_argument("--height", type=int, default=352)
    ap.add_argument("--length", type=int, default=124, help="frames @24 fps, 17k+5 grid (124 = ~5 s)")
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--sampler", default="res_multistep")
    ap.add_argument("--scheduler", default="simple")
    ap.add_argument("--shift-video", type=float, default=12.0)
    ap.add_argument("--shift-audio", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=None, help="default: stable hash of the file stem")
    ap.add_argument("--prompt", default="", help="prefix prepended to every pair's .txt content, joined by a newline")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--force", action="store_true", help="regenerate even if output exists")
    ap.add_argument("--allow-empty", action="store_true", help="generate pairs without a .txt using a generic prompt")
    ap.add_argument("--item-timeout", type=int, default=1800)
    ap.add_argument("--keep-server", action="store_true")
    args = ap.parse_args(normalize_argv(sys.argv[1:]))

    folder = Path(args.folder).expanduser().resolve()
    if not folder.is_dir():
        sys.exit(f"error: {folder} is not a directory")
    out_dir = Path(args.out_dir).expanduser().resolve() if args.out_dir else folder
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs, missing = collect_pairs(folder)
    print(f"{len(pairs)} pair(s) in {folder}", flush=True)
    for name in missing:
        print(f"  no .txt prompt for {name} — skipped", flush=True)
    if args.allow_empty:
        for img in (folder / m for m in missing):
            pairs.append((img, None))
        pairs.sort(key=lambda p: natural_key(p[0]))
    if not pairs:
        sys.exit("nothing to do")
    if args.limit:
        pairs = pairs[: args.limit]

    comfy_root = Path(args.comfy_root).expanduser().resolve()
    input_dir = comfy_root / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    workflow = json.loads(Path(args.workflow).read_text())

    base = f"http://{args.host}:{args.port}"
    proc = None
    if not server_up(base):
        print(f"starting ComfyUI from {comfy_root} (log: /tmp/batch_ref2va_server.log)", flush=True)
        proc = start_server(comfy_root, args.port, Path("/tmp/batch_ref2va_server.log"))
    else:
        print(f"using running server at {base}", flush=True)

    ok, failed, skipped = [], [], []
    try:
        for i, (img, txt) in enumerate(pairs, 1):
            out_path = out_dir / f"{img.stem}.mp4"
            if out_path.exists() and not args.force:
                print(f"[{i}/{len(pairs)}] {img.stem}: output exists, skip (--force to redo)", flush=True)
                skipped.append(img.stem)
                continue
            seed = args.seed if args.seed is not None else int(hashlib.sha1(img.stem.encode()).hexdigest()[:8], 16)
            # unique name in ComfyUI input dir so re-runs never mix files
            remote_name = f"batch_{seed}_{img.name}"
            shutil.copy2(img, input_dir / remote_name)
            file_text = txt.read_text(encoding="utf-8", errors="replace").strip() if txt else ""
            if args.prompt:
                text = args.prompt + ("\n" + file_text if file_text else "")
            elif file_text:
                text = file_text
            else:
                text = "Cinematic shot, gentle motion, natural lighting. Use <Picture 1> as the primary reference frame."
            wf = build_prompt(workflow, remote_name, text, args, seed, img.stem)
            print(f"[{i}/{len(pairs)}] {img.stem}: seed={seed} -> {out_path.name}", flush=True)
            try:
                dt = run_one(base, wf, out_path, args.item_timeout)
                print(f"    done in {dt:.0f} s ({out_path.stat().st_size / 1e6:.1f} MB)", flush=True)
                ok.append(img.stem)
            except Exception as e:
                print(f"    FAILED: {e}", flush=True)
                failed.append(img.stem)
    finally:
        if proc is not None and not args.keep_server:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()

    print(f"\nsummary: {len(ok)} generated, {len(skipped)} skipped, {len(failed)} failed", flush=True)
    if failed:
        print("failed: " + ", ".join(failed), flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()

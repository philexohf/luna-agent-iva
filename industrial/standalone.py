"""导出脚本包使用的独立视觉检测脚本（仅依赖 Pillow 与 numpy）。"""

STANDALONE_SCRIPT = '''#!/usr/bin/env python
"""导出的确定性视觉检测脚本（仅依赖 Pillow 与 numpy）。"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image
import numpy as np

DEFAULTS = {
    "score_threshold": 0.5,
    "min_area": 16,
    "dark_threshold": 40.0,
    "bright_threshold": 215.0,
    "area_ratio_threshold": 0.02,
    "pixel_ratio_threshold": 0.02,
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def detect(image_path: Path, params: dict) -> dict:
    with Image.open(image_path) as img:
        rgb = img.convert("RGB")
        orig_w, orig_h = rgb.size
        scale = 1.0
        if max(orig_w, orig_h) > 512:
            scale = 512.0 / max(orig_w, orig_h)
            rgb = rgb.resize((max(1, int(orig_w * scale)), max(1, int(orig_h * scale))), Image.BILINEAR)
        gray = np.asarray(rgb.convert("L"), dtype=np.float32)
    h, w = gray.shape
    mask = (gray < params["dark_threshold"]) | (gray > params["bright_threshold"])
    visited = np.zeros_like(mask, dtype=bool)
    comps = []
    ys, xs = np.nonzero(mask)
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if visited[y0, x0]:
            continue
        visited[y0, x0] = True
        stack = [(y0, x0)]
        pixels = []
        minx = maxx = x0
        miny = maxy = y0
        while stack:
            y, x = stack.pop()
            pixels.append((y, x))
            minx = min(minx, x); maxx = max(maxx, x)
            miny = min(miny, y); maxy = max(maxy, y)
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not visited[ny, nx]:
                    visited[ny, nx] = True
                    stack.append((ny, nx))
        comps.append((len(pixels), miny, minx, maxx - minx + 1, maxy - miny + 1, pixels))
    kept = [c for c in comps if c[0] >= params["min_area"]]
    kept.sort(key=lambda c: (c[1], c[2], -c[0]))
    total = float(w * h) or 1.0
    anomaly_ratio = float(np.count_nonzero(mask)) / total
    inv = (1.0 / scale) if scale else 1.0
    defects = []
    max_area_ratio = 0.0
    image_mean = float(gray.mean())
    for area, y, x, bw, bh, pixels in kept:
        vals = [float(gray[py, px]) for py, px in pixels]
        mean_val = sum(vals) / len(vals) if vals else image_mean
        defect_type = "dark" if mean_val < image_mean else "bright"
        area_ratio = float(area) / total
        max_area_ratio = max(max_area_ratio, area_ratio)
        defects.append({
            "type": defect_type,
            "bbox": [int(round(x * inv)), int(round(y * inv)), max(1, int(round(bw * inv))), max(1, int(round(bh * inv)))],
            "score": round(min(1.0, area_ratio / params["area_ratio_threshold"]), 4),
            "area_ratio": round(area_ratio, 6),
        })
    score = 0.5 * min(1.0, max_area_ratio / params["area_ratio_threshold"]) + 0.5 * min(1.0, anomaly_ratio / params["pixel_ratio_threshold"])
    score = round(min(1.0, score), 4)
    verdict = "NG" if (score >= params["score_threshold"] or bool(defects)) else "OK"
    return {"score": score, "verdict": verdict, "defects": defects, "width": orig_w, "height": orig_h, "anomaly_ratio": round(anomaly_ratio, 6)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(Path(__file__).with_name("config.json")))
    parser.add_argument("--workspace", default=".")
    parser.add_argument("--images", nargs="*", default=None)
    parser.add_argument("--output", default=str(Path(__file__).with_name("results.json")))
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    params = {**DEFAULTS, **(cfg.get("params") or {})}
    images = args.images if args.images is not None else list(cfg.get("images") or [])
    workspace = Path(args.workspace)
    results = []
    for rel in sorted(images):
        path = Path(rel)
        if not path.is_absolute():
            path = workspace / rel
        outcome = detect(path, params)
        results.append({"file": rel, "sha256": sha256(path), **outcome})
    ng = sum(1 for item in results if item.get("verdict") == "NG")
    payload = {
        "results": results,
        "metrics": {"labeled": False, "total": len(results), "ng": ng, "ok": len(results) - ng, "ng_ratio": round(ng / len(results), 6) if results else 0.0},
    }
    Path(args.output).write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(payload["metrics"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

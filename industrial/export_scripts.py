"""导出脚本模板：ultralytics YOLO 独立推理脚本。"""

ULTRALYTICS_STANDALONE_SCRIPT = '''#!/usr/bin/env python
"""导出的 YOLO/ultralytics 确定性推理脚本。"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _patch_aattn_forward() -> None:
    try:
        from ultralytics.nn.modules.block import AAttn
    except Exception:
        return
    if getattr(AAttn, "_luna_aattn_patched", False):
        return
    original = AAttn.forward

    def compatible(self, x):
        if hasattr(self, "qkv"):
            return original(self, x)
        B, C, H, W = x.shape
        N = H * W
        qk = self.qk(x).flatten(2).transpose(1, 2)
        v = self.v(x).flatten(2).transpose(1, 2)
        if self.area > 1:
            qk = qk.reshape(B * self.area, N // self.area, C * 2)
            v = v.reshape(B * self.area, N // self.area, C)
            B, N, _ = qk.shape
        q, k = qk.view(B, N, self.num_heads, self.head_dim * 2).permute(0, 2, 3, 1).split([self.head_dim, self.head_dim], dim=2)
        v = v.view(B, N, self.num_heads, self.head_dim).permute(0, 2, 3, 1)
        attn = (q.transpose(-2, -1) @ k) * (self.head_dim ** -0.5)
        attn = attn.softmax(dim=-1)
        x = v @ attn.transpose(-2, -1)
        x = x.permute(0, 3, 1, 2)
        v = v.permute(0, 3, 1, 2)
        if self.area > 1:
            x = x.reshape(B // self.area, N * self.area, C)
            v = v.reshape(B // self.area, N * self.area, C)
            B, N, _ = x.shape
        x = x.reshape(B, H, W, C).permute(0, 3, 1, 2).contiguous()
        v = v.reshape(B, H, W, C).permute(0, 3, 1, 2).contiguous()
        x = x + self.pe(v)
        return self.proj(x)

    AAttn.forward = compatible
    AAttn._luna_aattn_patched = True


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(Path(__file__).with_name("config.json")))
    parser.add_argument("--workspace", default=".")
    parser.add_argument("--images", nargs="*", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output", default=str(Path(__file__).with_name("results.json")))
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    here = Path(__file__).resolve().parent
    model_cfg = cfg.get("model") or {}
    weights = model_cfg.get("weights_path") or model_cfg.get("weights") or ""
    if not weights:
        raise SystemExit("config.model.weights_path 缺失")
    weights_path = Path(weights)
    if not weights_path.is_absolute():
        weights_path = here / weights_path
    if not weights_path.is_file():
        raise SystemExit(f"模型权重不存在: {weights_path}")

    _patch_aattn_forward()
    from ultralytics import YOLO

    yolo = YOLO(str(weights_path))
    params = cfg.get("params") or {}
    device = args.device if args.device is not None else str(cfg.get("device") or "cpu")
    images = args.images if args.images is not None else list(cfg.get("images") or [])
    workspace = Path(args.workspace)
    results = []
    names = getattr(yolo, "names", {}) or {}
    for rel in sorted(images):
        image_path = Path(rel)
        if not image_path.is_absolute():
            image_path = workspace / rel
        with Image.open(image_path) as img:
            orig_w, orig_h = img.size
        kwargs = {
            "source": str(image_path),
            "conf": float(params.get("conf", 0.25)),
            "iou": float(params.get("iou", 0.45)),
            "imgsz": int(params.get("imgsz", 640)),
            "max_det": int(params.get("max_det", 300)),
            "verbose": False,
        }
        if device and device.lower() not in ("auto", "none"):
            kwargs["device"] = device
        preds = yolo.predict(**kwargs)
        result = preds[0] if preds else None
        boxes = getattr(result, "boxes", None) if result is not None else None
        defects = []
        if boxes is not None and len(boxes) > 0:
            for i in range(len(boxes)):
                cls_id = int(boxes.cls[i].item())
                conf = float(boxes.conf[i].item())
                x1, y1, x2, y2 = [float(v) for v in boxes.xyxy[i].tolist()]
                bw = max(1.0, x2 - x1)
                bh = max(1.0, y2 - y1)
                label = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else str(cls_id)
                area_ratio = (bw * bh) / max(1.0, float(orig_w) * float(orig_h))
                defects.append({
                    "type": str(label),
                    "bbox": [round(x1, 1), round(y1, 1), round(bw, 1), round(bh, 1)],
                    "score": round(conf, 4),
                    "area_ratio": round(min(1.0, area_ratio), 6),
                })
        defects.sort(key=lambda d: (-float(d["score"]), d["bbox"][1], d["bbox"][0]))
        score = max((float(d["score"]) for d in defects), default=0.0)
        results.append({
            "file": rel,
            "sha256": sha256(image_path),
            "score": round(score, 4),
            "verdict": "NG" if defects else "OK",
            "defects": defects,
            "width": int(orig_w),
            "height": int(orig_h),
            "anomaly_ratio": round(min(1.0, sum(float(d["area_ratio"]) for d in defects)), 6),
        })
    ng = sum(1 for item in results if item.get("verdict") == "NG")
    payload = {
        "results": results,
        "metrics": {
            "labeled": False,
            "total": len(results),
            "ng": ng,
            "ok": len(results) - ng,
            "ng_ratio": round(ng / len(results), 6) if results else 0.0,
        },
    }
    Path(args.output).write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(payload["metrics"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

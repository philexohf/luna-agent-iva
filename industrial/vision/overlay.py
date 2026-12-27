"""结果叠加图：在原图上绘制 bbox、标签与判定。"""

from __future__ import annotations

from pathlib import Path
from typing import Any, BinaryIO

from ..util import safe_segment


def draw_overlay(image_path: str | Path | BinaryIO, result: dict[str, Any], out_path: str | Path) -> Path:
    from PIL import Image, ImageDraw

    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(image_path) as img:
        canvas = img.convert("RGB")
    draw = ImageDraw.Draw(canvas)
    verdict = str(result.get("verdict", "?"))
    color = (220, 40, 40) if verdict == "NG" else (40, 170, 80)
    for defect in result.get("defects") or []:
        bbox = defect.get("bbox")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            continue
        x, y, w, h = [int(round(float(v))) for v in bbox]
        for polygon in defect.get("polygons", []):
            if len(polygon) >= 3:
                points = [tuple(p) for p in polygon]
                draw.line(points + points[:1], fill=(255, 210, 0), width=2)
        draw.rectangle([x, y, x + w, y + h], outline=color, width=max(2, min(canvas.size) // 200))
        label = f"{defect.get('type', 'defect')} {float(defect.get('score', 0)):.2f}"
        draw.text((x + 3, max(0, y - 12)), label, fill=color)
    draw.text((4, 4), f"{verdict} score={float(result.get('score', 0)):.3f}", fill=color)
    canvas.save(target)
    return target


def overlay_filename(index: int, name: str) -> str:
    stem = Path(name).stem
    clean = safe_segment(stem or f"img{index}", "name")
    return f"{index:04d}_{clean}.png"

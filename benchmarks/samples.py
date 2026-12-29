"""Deterministic fixtures and isolated imports for small, labelled image sets."""

import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

from luna_industrial.industrial.util import resolve_within, stable_hash
from luna_industrial.industrial.vision.runner import MAX_IMAGES_PER_RUN


# Intensities of two OK and two NG features per split. None means bare metal.
CASES = {
    "clean": ((None, 150, 10, 20), (None, 160, 12, 24)),
    "glare": ((None, 224, 10, 20), (None, 222, 11, 21)),
    "faint_defect": ((None, 150, 45, 20), (None, 160, 48, 18)),
    "shift": ((None, 224, 10, 20), (None, 220, 226, 18)),
    "only_ok": ((None, 224), (None, 160, 12, 24)),
    "overexposed": ((None, 150, 10, 20), (None, 160, 12, 24)),
    "underexposed": ((None, 150, 10, 20), (None, 160, 12, 24)),
    "blur": ((None, 150, 10, 20), (None, 160, 12, 24)),
    "imbalanced": ((None, 150, 45, 12, 15, 18, 20, 22, 24, 26), (None, 160, 48, 18)),
}


def synthetic(name, root):
    rows = []
    for split, levels in zip(("tune", "test"), CASES[name]):
        for i, level in enumerate(levels):
            background = {"overexposed": 220, "underexposed": 30}.get(name, 120)
            image = Image.new("L", (64, 64), background + i + 4 * (split == "test"))
            if level is not None:
                x = 12 if split == "tune" else 32
                ImageDraw.Draw(image).rectangle((x, 16, x + 11, 31), fill=level)
            if name == "blur":
                image = image.filter(ImageFilter.GaussianBlur(5))
            stem = f"{split}_{i}"
            image.save(root / (stem + ".png"))
            rows.append(dict(file=stem + ".png", split=split, group=stem, label="OK" if i < 2 else "NG"))
    return rows


def prepare(workspace, source, case, manifest=None):
    if manifest is None:
        rows = synthetic(case, source)
    else:
        source = manifest.parent.resolve()
        data = json.loads(manifest.read_text(encoding="utf-8-sig"))
        rows = data.get("samples") if isinstance(data, dict) else None
    if not isinstance(rows, list) or not rows or len(rows) > 2 * MAX_IMAGES_PER_RUN:
        raise ValueError("samples 必须是非空数组，每组最多 500 张图")
    splits = {"tune": {}, "test": {}}
    groups, hashes, fingerprint = {}, set(), []
    for i, row in enumerate(rows):
        if not isinstance(row, dict) or not all(isinstance(row.get(k), str) and row[k].strip()
                                                for k in ("file", "label", "split", "group")):
            raise ValueError(f"第 {i+1} 条样本需要 file、label、split、group")
        split, label, group = row["split"], row["label"], row["group"].strip()
        if split not in splits or label not in ("OK", "NG"):
            raise ValueError("split 仅支持 tune/test，label 仅支持 OK/NG")
        if groups.setdefault(group, split) != split:
            raise ValueError("同一工件或批次不能跨组")
        if len(splits[split]) >= MAX_IMAGES_PER_RUN:
            raise ValueError("单组样本数超过执行器上限")
        if Path(row["file"]).is_absolute():
            raise ValueError("图片须使用清单目录下的相对路径")
        path = resolve_within(source, row["file"])
        with Image.open(path) as im:
            rgb = im.convert("RGB")
        # Compare decoded pixels, including dimensions, independently of metadata.
        digest = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
        if digest in hashes:
            raise ValueError("存在重复图片，不能重复计分或跨组使用")
        hashes.add(digest)
        filename = f"sample_{i:04d}.png"
        rgb.info.clear()
        rgb.save(workspace / filename)
        splits[split][filename] = label
        fingerprint.append((split, group, label, digest))
    if not splits["tune"] or len(set(splits["test"].values())) != 2:
        raise ValueError("调参集不能为空，独立测试集须包含 OK 和 NG")
    return splits, stable_hash(fingerprint)

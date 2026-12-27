"""Configuration and ZIP reader shared by the optional dual-annotation scripts."""
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path, PurePosixPath
import zipfile

from PIL import Image


def load_profile(root):
    custom = os.getenv("LUNA_DATASET_PROFILE")
    path = Path(custom).expanduser() if custom else root / "dataset.json"
    if not path.is_file():
        raise ValueError("Provide dataset.json in the dataset root or set LUNA_DATASET_PROFILE")
    cfg = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(cfg, dict):
        raise ValueError("Expected a JSON object")
    cfg.setdefault("review_tasks", cfg.get("tasks"))
    cfg.setdefault("aliases", {})
    cfg.setdefault("group_mode", "folder")
    cfg.setdefault("allow_empty", False)
    for key in ("tasks", "review_tasks", "annotators"):
        items = cfg.get(key)
        if (not isinstance(items, list) or not items or not all(isinstance(x, str) and x.strip() for x in items)
                or len(set(items)) != len(items)):
            raise ValueError(f"Expected distinct nonempty names for {key}")
    if len(cfg["annotators"]) != 2:
        raise ValueError("Exactly two independent annotation sources are required")
    for key in ("archives", "image_dir", "annotation_dir"):
        if not isinstance(cfg.get(key), str) or not cfg[key].strip():
            raise ValueError(f"Missing {key}")
    if cfg["group_mode"] not in ("folder", "first_token"):
        raise ValueError("group_mode must be folder or first_token")
    if type(cfg["allow_empty"]) is not bool or not isinstance(cfg["aliases"], dict):
        raise ValueError("Expected a boolean allow_empty and an aliases object")
    if not all(isinstance(x, str) and x.strip() for item in cfg["aliases"].items() for x in item):
        raise ValueError("aliases must map nonempty strings to nonempty strings")
    pair = cfg.get("cross_pair")
    if pair is not None and (not isinstance(pair, list) or len(pair) != 2
                             or not all(isinstance(x, str) for x in pair) or len(set(pair)) != 2 or not set(pair) <= set(cfg["review_tasks"])):
        raise ValueError("cross_pair must contain two distinct review labels")
    return cfg


def archives(root, cfg):
    pattern = cfg["archives"]
    if Path(pattern).is_absolute() or ".." in Path(pattern).parts:
        raise ValueError("archives must be a relative glob under the dataset root")
    files = sorted(p for p in root.glob(pattern) if p.is_file())
    if not files or any(not p.resolve().is_relative_to(root.resolve()) for p in files):
        raise ValueError("No matching archives or archive outside the dataset root")
    return files


def pairs(path, cfg):
    """Read images in memory, never extract archive members to the filesystem."""
    with zipfile.ZipFile(path) as z:
        names = set(z.namelist())
        for name in sorted(names):
            member = PurePosixPath(name)
            if member.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
                continue
            if cfg["image_dir"] not in member.parts[:-1]:
                continue
            index = member.parts.index(cfg["image_dir"])
            prefix, tail = member.parts[:index], member.parts[index+1:]
            refs = [PurePosixPath(*prefix, cfg["annotation_dir"], who, *tail).as_posix() + ".json"
                    for who in cfg["annotators"]]
            if not all(ref in names for ref in refs):
                continue
            docs = [json.loads(z.read(ref)) for ref in refs]
            if not all(d.get("valid") is True and d.get("rotate", 0) == 0 for d in docs):
                continue
            for doc in docs:
                objects = [o for o in doc["step_1"]["result"]
                           if o.get("valid") is True and len(o.get("pointList", [])) >= 3]
                if not objects and doc["step_1"]["result"]:
                    break
                for obj in objects:
                    obj["attribute"] = cfg["aliases"].get(obj["attribute"], obj["attribute"])
                doc["step_1"]["result"] = objects
            else:
                if not cfg["allow_empty"] and not all(d["step_1"]["result"] for d in docs):
                    continue
                raw = z.read(name)
                with Image.open(BytesIO(raw)) as image:
                    if any(image.size != (d["width"], d["height"]) for d in docs):
                        continue
                    size = image.size
                group = member.parent.name
                if cfg["group_mode"] == "first_token":
                    group = group.split()[0]
                yield name, group, hashlib.sha256(raw).hexdigest(), raw, size, docs

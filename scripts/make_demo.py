"""Create a reproducible, synthetic two-rater dataset without real images."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image, ImageDraw


def generate(root):
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise ValueError("Choose an empty dataset directory")
    template = Path(__file__).with_name("dataset.example.json").read_bytes()
    cfg = json.loads(template)
    (root / "dataset.json").write_bytes(template)
    rng = np.random.default_rng(42)
    for batch in range(2):
        with zipfile.ZipFile(root / f"batch_{batch}.zip", "x") as archive:
            for group in range(30):
                for variant in range(4):
                    name = f"group_{batch}_{group}/{variant}.png"
                    image = Image.fromarray(rng.integers(30, 180, (96, 96), dtype=np.uint8)).convert("RGB")
                    objects = []
                    for index, label in enumerate(cfg["tasks"]):
                        if not variant & (1 << index):
                            continue
                        x, y = rng.integers(6, 24, 2).tolist()
                        x += index * 42
                        w, h = (6, 56) if index == 0 else (24, 24)
                        points = [(x, y), (x+w, y), (x+w, y+h), (x, y+h)]
                        ImageDraw.Draw(image).polygon(points, fill="white" if index == 0 else "black")
                        objects.append(dict(valid=True, attribute=label, pointList=[dict(x=a, y=b) for a, b in points]))
                    buf = BytesIO()
                    image.save(buf, format="PNG")
                    archive.writestr(f"images/{name}", buf.getvalue())
                    for i, reviewer in enumerate(cfg["annotators"]):
                        annotations = [] if i and group == 0 and variant == 1 else objects
                        doc = dict(width=96, height=96, valid=True, rotate=0, step_1=dict(result=annotations))
                        archive.writestr(f"annotations/{reviewer}/{name}.json", json.dumps(doc))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    generate(parser.parse_args().root)

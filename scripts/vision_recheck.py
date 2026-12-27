"""Re-score saved checkpoints, with paired comparisons on the same proxy groups."""
import argparse
from dataset_profile import load_profile
import json
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torchvision import models

from vision_baseline import BACKBONES, file_sha256, metrics, read_data, split_groups, stable_hash
from vision_finetune import predict


def intervals(groups, y, prediction):
    _, inverse = np.unique(groups, return_inverse=True)
    counts = np.zeros((inverse.max()+1, 4), dtype=int)
    np.add.at(counts, (inverse, 2*y + prediction.astype(int)), 1)
    draws = np.random.default_rng(42).integers(len(counts), size=(5000, len(counts)))
    tn, fp, fn, tp = counts[draws].sum(1).T
    positive = tp + fn > 0
    return dict(accuracy=np.percentile((tp+tn)/(tp+tn+fp+fn), [2.5, 97.5]).tolist(),
                recall=np.percentile(tp[positive]/(tp+fn)[positive], [2.5, 97.5]).tolist())


from luna_industrial.industrial.vision.runtime import checkpoint_path, training_device


def main(root, baseline, out):
    cfg = load_profile(root)
    tasks = tuple(cfg["tasks"])
    torch.set_num_threads(4)
    device = training_device(torch)
    report = json.loads((out/"metrics.json").read_bytes())
    rows, labels, groups, _ = read_data(root, cfg)
    masks = split_groups(groups, labels, np.array([r[3] for r in rows]))
    assert stable_hash([[rows[i][4] for i in np.flatnonzero(m)] for m in masks]) == report["split_hash"]
    ids = np.flatnonzero(masks[2])
    weights = BACKBONES["mobilenet_v3_large"]
    path = checkpoint_path(torch, weights)
    transform = weights.transforms()
    images = []
    for i in ids:
        with Image.open(BytesIO(rows[i][2])) as im:
            images.append(transform(im.convert("RGB")))
    x = torch.stack(images).to(device)
    results = {}
    for j, task in enumerate(tasks):
        config = report["tasks"][task]
        selected = labels[ids, j] >= 0
        idx = torch.tensor(np.flatnonzero(selected), device=device)
        y = labels[ids[selected], j]
        probe = np.load(baseline/f"probe_{j}.npz", allow_pickle=False)
        assert str(probe["checkpoint_sha256"]) == file_sha256(path) and str(probe["task"]) == task
        model = models.mobilenet_v3_large(weights=None)
        model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        model.classifier = nn.Linear(960, 1)
        model.classifier.load_state_dict(dict(weight=torch.from_numpy(probe["coef"]),
                                              bias=torch.from_numpy(probe["intercept"])))
        model.to(device)
        base = predict(model, x, idx)
        checkpoint = out / f"mobile_{j}.pt"
        assert file_sha256(checkpoint) == config["sha256"]
        model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location=device)["state_dict"])
        tuned = predict(model, x, idx)
        t = config["threshold"]
        result = dict(baseline=metrics(y, base), threshold_only=metrics(y, base, config["history"][0]["threshold"]),
                      tuned_fixed=metrics(y, tuned), tuned_threshold=metrics(y, tuned, t),
                      ci95=intervals(groups[ids[selected]], y, tuned >= t))
        for key in ["tp", "fp", "tn", "fn"]:
            assert result["tuned_threshold"][key] == config["test"][key]
        results[task] = result
        print(task, result)
    (out/"comparison.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("root", "baseline", "out"):
        parser.add_argument(key, type=Path)
    main(**vars(parser.parse_args()))

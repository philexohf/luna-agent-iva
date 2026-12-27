"""Local MobileNet V3 tuning. Select each classifier on validation data only."""
import argparse
from dataset_profile import load_profile
import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from PIL import Image
from io import BytesIO
from torchvision import models
from vision_baseline import (BACKBONES, check_luna, file_sha256, metrics, read_data,
                           split_groups, stable_hash)


def choose_threshold(y, scores):
    # Maximize the smaller margin over the two 85% targets; resolve ties by balance.
    levels = np.unique(np.r_[.5, scores])
    p = scores[:, None] >= levels
    acc = (p == y[:, None]).mean(0)
    recall = p[y == 1].mean(0)
    bal = (recall + 1 - p[y == 0].mean(0)) / 2
    k = np.lexsort((-np.abs(levels - .5), bal, np.minimum(acc, recall)))[-1]
    t = float(levels[k])
    return t, metrics(y, scores, t)


@torch.no_grad()
def predict(net, images, idx):
    net.eval()
    return torch.cat([net(images[b]).flatten() for b in idx.split(48)]).sigmoid().cpu().numpy()


def tune(net, images, y, tr, va, device):
    history = []
    best = None
    target = torch.tensor(y, device=device, dtype=torch.float32)
    train = torch.tensor(np.flatnonzero(tr), device=device)
    valid = torch.tensor(np.flatnonzero(va), device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((y[tr] == 0).sum() / y[tr].sum(),
                                                           dtype=torch.float32, device=device))
    for epoch in range(9):
        if epoch in (1, 4):
            depth = 3 if epoch == 1 else 7
            net.features.requires_grad_(False)
            net.features[-depth:].requires_grad_(True)
            optimizer = torch.optim.AdamW([
                {"params": net.features[-depth:].parameters(), "lr": 5e-5 if epoch == 1 else 2e-5},
                {"params": net.classifier.parameters(), "lr": 3e-4}], weight_decay=.01)
        if epoch:
            net.train()
            for layer in net.modules():
                if isinstance(layer, nn.BatchNorm2d):
                    layer.eval()
            for batch in train[torch.randperm(len(train), device=device)].split(32):
                x = images[batch]
                x = torch.where(torch.rand(len(x), 1, 1, 1, device=device) < .5, x.flip(-1), x)
                optimizer.zero_grad(set_to_none=True)
                loss = loss_fn(net(x).flatten(), target[batch])
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite training loss")
                loss.backward()
                optimizer.step()
        scores = predict(net, images, valid)
        t, m = choose_threshold(y[va], scores)
        history.append(dict(epoch=epoch, threshold=t, validation=m, fixed=metrics(y[va], scores)))
        rank = (min(m["accuracy"], m["recall"]), m["balanced"], m["auc"])
        if best is None or rank > best[0]:
            best = rank, epoch, copy.deepcopy(net.state_dict())
        print("epoch", epoch, "threshold/accuracy/recall/AUC",
              np.round([t, m["accuracy"], m["recall"], m["auc"]], 4), flush=True)
    return history, best[1], best[2]


from luna_industrial.industrial.vision.runtime import checkpoint_path, training_device


def main(root, baseline, out):
    cfg = load_profile(root)
    tasks = tuple(cfg["tasks"])
    torch.manual_seed(42)
    torch.set_num_threads(4)
    device = training_device(torch)
    previous = json.loads((baseline / "metrics.json").read_bytes())
    rows, labels, groups, counts = read_data(root, cfg)
    masks = split_groups(groups, labels, np.array([r[3] for r in rows]))
    assert all(counts[k] == previous["counts"][k] for k in ("paired", "unique", "groups"))
    backbone = "mobilenet_v3_large"
    weights = BACKBONES[backbone]
    path = checkpoint_path(torch, weights)
    transform = weights.transforms()
    images = torch.empty((len(rows), 3, 224, 224), device=device)
    for i, row in enumerate(rows):
        with Image.open(BytesIO(row[2])) as im:
            images[i] = transform(im.convert("RGB"))
    out.mkdir(parents=True, exist_ok=True)
    report = {}
    for j, task in enumerate(tasks):
        print(task, flush=True)
        net = models.mobilenet_v3_large(weights=None)
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        probe = np.load(baseline / f"probe_{j}.npz", allow_pickle=False)
        assert str(probe["checkpoint_sha256"]) == file_sha256(path) and str(probe["task"]) == task
        net.classifier = nn.Linear(960, 1)
        net.classifier.load_state_dict({"weight": torch.from_numpy(probe["coef"]),
                                        "bias": torch.from_numpy(probe["intercept"])})
        net.to(device)
        y = labels[:, j]
        tr, va, te = [mask & (y >= 0) for mask in masks]
        assert [int(x.sum()) for x in (tr, va, te)] == [s["n"] for s in previous["tasks"][task]["splits"]]
        history, epoch, state = tune(net, images, y, tr, va, device)
        ref = previous["tasks"][task]["models"][backbone]["validation"]
        assert all(history[0]["fixed"][k] == ref[k] for k in ("tp", "tn", "fp", "fn"))
        threshold = history[epoch]["threshold"]
        checkpoint = out / f"mobile_{j}.pt"
        torch.save(dict(state_dict=state, task=task, threshold=threshold, epoch=epoch,
                        backbone=backbone, transform=weights.name), checkpoint)
        report[task] = dict(epoch=epoch, threshold=threshold, history=history, sha256=file_sha256(checkpoint))
    for j, task in enumerate(tasks):
        saved = torch.load(out / f"mobile_{j}.pt", map_location=device, weights_only=True)
        net.load_state_dict(saved["state_dict"])
        y = labels[:, j]
        idx = np.flatnonzero(masks[2] & (y >= 0))
        scores = predict(net, images, torch.tensor(idx, device=device))
        threshold = saved["threshold"]
        result = check_luna(rows, idx, y, scores, backbone, report[task]["sha256"], device,
                            threshold=threshold)
        report[task].update(test=result, fixed_test=metrics(y[idx], scores), luna_verified=True)
        print(task, saved["epoch"], result, flush=True)
    payload = dict(tasks=report, split_hash=stable_hash([[rows[i][4] for i in np.flatnonzero(m)] for m in masks]))
    (out / "metrics.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    main(args.root, args.baseline, args.out)

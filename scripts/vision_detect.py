"""Offline YOLOv8n localization pilot. Train on rater 1 and score against each rater."""
import argparse
from dataset_profile import load_profile
import json
import os
from pathlib import Path

os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
os.environ.setdefault("YOLO_VERBOSE", "false")
# Load SciPy/sklearn before Ultralytics to avoid native import stack overflow on Windows.
from vision_baseline import read_data, split_groups, stable_hash
import numpy as np
import torch
from torchvision.ops import box_convert
from ultralytics.nn.tasks import DetectionModel, SegmentationModel
from ultralytics.cfg import get_cfg

from luna_industrial.industrial.vision.spatial import prepare, predict, score
from luna_industrial.industrial.vision.runtime import training_device


def main(root, out, split_report, epochs, transfer=None):
    cfg = load_profile(root)
    tasks = tuple(cfg["tasks"])
    device = training_device(torch)
    mixed = device.startswith("cuda")
    SIZE = 640 if transfer else 320
    torch.manual_seed(42)
    torch.set_num_threads(4)
    docs = []
    rows, labels, groups, _ = read_data(root, cfg, docs)
    masks = split_groups(groups, labels, np.array([r[3] for r in rows]))
    split_hash = stable_hash([[rows[i][4] for i in np.flatnonzero(m)] for m in masks])
    assert json.loads(split_report.read_bytes())["split_hash"] == split_hash
    train, val, test = [np.flatnonzero(m) for m in masks]
    print("images", len(train), len(val), len(test), flush=True)
    x, truth, truth_masks = zip(*(prepare(row[2], pair, tasks, SIZE, bool(transfer)) for row, pair in zip(rows, docs)))
    images = torch.stack(x).to(device)
    del x, docs, rows
    targets = []
    for boxes, _ in truth:
        b = boxes.clone()
        b[:, 1:] = box_convert(b[:, 1:], "xyxy", "cxcywh") / SIZE
        targets.append(b)
    if transfer:
        if json.loads((transfer.parent/"metrics.json").read_bytes())["split_hash"] != split_hash:
            raise ValueError("Incompatible detector split")
        net = SegmentationModel("yolov8n-seg.yaml", nc=len(tasks), verbose=False)
        init = torch.load(transfer, weights_only=True, map_location="cpu")
        assert tuple(init["classes"]) == tasks
        missing, unexpected = net.load_state_dict(init["state_dict"], strict=False)
        if unexpected or any(".proto." not in k and ".cv4." not in k for k in missing):
            raise ValueError("Incompatible detector weights")
        print("Transferred", len(init["state_dict"]), "tensors", flush=True)
    else:
        net = DetectionModel("yolov8n.yaml", nc=len(tasks), verbose=False)
    net.to(device)
    net.args = get_cfg()
    net.args.overlap_mask = False
    optimizer = torch.optim.AdamW(net.parameters(), lr=.0004 if transfer else .001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=.0001)
    scaler = torch.amp.GradScaler("cuda", enabled=mixed)
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / ("segment.pt" if transfer else "detector.pt")
    best, history = -1, []
    rng = np.random.default_rng(42)
    for epoch in range(1, epochs+1):
        net.train()
        order = rng.permutation(train)
        losses = []
        bs = 12 if transfer else 32
        for start in range(0, len(order), bs):
            ids = order[start:start+bs]
            data = images[ids].float()/255
            boxes = []
            flip = rng.random(len(ids)) < .5
            data[flip] = data[flip].flip(-1)
            for j, i in enumerate(ids):
                b = targets[i].clone()
                if flip[j]:
                    b[:, 1] = 1 - b[:, 1]
                boxes.append(torch.cat((torch.full((len(b), 1), j), b), dim=1))
            t = torch.cat(boxes).to(device)
            batch = dict(img=data, batch_idx=t[:, 0], cls=t[:, 1:2], bboxes=t[:, 2:])
            if transfer:
                batch["masks"] = torch.cat([truth_masks[i][0].flip(-1) if flip[j] else truth_masks[i][0]
                                             for j, i in enumerate(ids)]).to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=mixed):
                loss = net(batch)[0].sum() / len(ids)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 10.)
            scaler.step(optimizer)
            scaler.update()
            losses.append(loss.item())
        schedule.step()
        preds, masks_val = predict(net, images, val, tasks, SIZE, bool(transfer))
        val_result = score(preds, truth, 0, tasks, masks_val, truth_masks)
        del preds, masks_val
        mean_ap = np.mean([m["ap50"] for m in val_result.values()])
        history.append(dict(epoch=epoch, loss=float(np.mean(losses)), validation=val_result))
        print(epoch, round(history[-1]["loss"], 4), "val mAP50", round(mean_ap, 4), flush=True)
        if mean_ap > best:
            best = mean_ap
            torch.save(dict(state_dict=net.state_dict(), epoch=epoch, classes=tasks, size=SIZE),
                       checkpoint)
    saved = torch.load(checkpoint, weights_only=True)
    net.load_state_dict(saved["state_dict"])
    preds, test_masks = predict(net, images, test, tasks, SIZE, bool(transfer))
    results = [score(preds, truth, i, tasks) for i in range(2)]
    print("selected epoch", saved["epoch"], results)
    report = dict(split_hash=split_hash, epoch=saved["epoch"], history=history, test_by_rater=results)
    if transfer:
        report["mask_test_by_rater"] = [score(preds, truth, i, tasks, test_masks, truth_masks) for i in range(2)]
        print("mask AP50", report["mask_test_by_rater"])
    (out/"metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("split_report", type=Path)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--transfer", type=Path)
    main(**vars(parser.parse_args()))

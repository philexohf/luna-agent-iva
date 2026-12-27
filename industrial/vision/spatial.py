"""Offline one-class YOLO training and shared localization metrics."""
import os
from pathlib import Path
from io import BytesIO

os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(__file__).resolve().parents[2] / "data" / "oral_yolo_config"))
Path(os.environ["YOLO_CONFIG_DIR"]).mkdir(parents=True, exist_ok=True)

import torch
import numpy as np
from PIL import Image, ImageDraw
from torchvision.ops import box_iou, box_convert, batched_nms
from ultralytics.nn.tasks import DetectionModel, SegmentationModel
from ultralytics.cfg import get_cfg
from ultralytics.utils.ops import process_mask

TASKS = ("NG",)


def prepare(data, docs, tasks, size, segment):
    with Image.open(BytesIO(data)) as im:
        im = im.convert("RGB")
        w, h = im.size
        im.thumbnail((size, size))
        canvas = Image.new("RGB", (size, size), (114, 114, 114))
        x, y = (size-im.width)//2, (size-im.height)//2
        canvas.paste(im, (x, y))
        scale = np.array([im.width / w, im.height / h])
    truth, masks = [], []
    for doc in docs:
        boxes, shapes = [], []
        for item in doc["step_1"]["result"]:
            if item["attribute"] not in tasks or not item.get("valid") or len(item["pointList"]) < 3:
                continue
            points = np.array([[p["x"], p["y"]] for p in item["pointList"]])
            points = np.clip(points, [0, 0], [w, h]) * scale + [x, y]
            lo, hi = points.min(0), points.max(0)
            if (hi > lo).all():
                boxes.append([tasks.index(item["attribute"]), *lo, *hi])
                if segment:
                    mask = Image.new("L", (size//4, size//4))
                    ImageDraw.Draw(mask).polygon([tuple(p) for p in points / 4], fill=1)
                    shapes.append(torch.from_numpy(np.array(mask)))
        masks.append(torch.stack(shapes) if shapes else torch.empty(0, size//4, size//4, dtype=torch.uint8))
        truth.append(torch.tensor(boxes, dtype=torch.float32).reshape(-1, 5))
    return torch.from_numpy(np.array(canvas)).permute(2, 0, 1), truth, masks


@torch.no_grad()
def predict(net, images, indices, tasks, size, segment):
    net.eval()
    preds, masks = {}, {}
    for start in range(0, len(indices), 12):
        subset = indices[start:start+12]
        raw = net(images[subset].float()/255)[0]
        if segment:
            raw, proto = raw
        for b, (i, p) in enumerate(zip(subset, raw.transpose(1, 2))):
            score, cls = p[:, 4:4+len(tasks)].max(1)
            pick = score.topk(300).indices
            boxes = box_convert(p[pick, :4], "cxcywh", "xyxy").clamp(0, size)
            score, cls = score[pick], cls[pick]
            kept = batched_nms(boxes, score, cls, .5)[:100]
            preds[i] = torch.cat((cls[kept, None], score[kept, None], boxes[kept]), dim=1).cpu()
            if segment:
                masks[i] = process_mask(proto[b], p[pick[kept], 4+len(tasks):], boxes[kept], (size, size)).byte().cpu()
    return preds, masks


def score(preds, targets, rater, tasks, masks=None, truth_masks=None):
    output = {}
    for c, task in enumerate(tasks):
        hits, total = [], 0
        for i, detections in preds.items():
            truth = targets[i][rater]
            truth = truth[truth[:, 0] == c, 1:]
            total += len(truth)
            ds = detections[detections[:, 0] == c]
            if masks and len(truth) and len(ds):
                a = masks[i][detections[:, 0] == c].flatten(1).float()
                b = truth_masks[i][rater][targets[i][rater][:, 0] == c].flatten(1).float()
                inter = a @ b.T
                matches = (inter / (a.sum(1)[:, None] + b.sum(1) - inter).clamp_min(1)).numpy()
            else:
                matches = box_iou(ds[:, 2:], truth).numpy()
            for j, conf in enumerate(ds[:, 1].tolist()):
                ok = len(truth) > 0 and matches[j].max() >= .5
                if ok:
                    matches[:, matches[j].argmax()] = 0
                hits.append((conf, int(ok)))
        if total == 0:
            raise ValueError("No boxes for " + task)
        tp = np.cumsum([h[1] for h in sorted(hits, key=lambda h: -h[0])])
        recall = tp / total
        precision = tp / np.arange(1, len(tp)+1)
        ap = np.mean([precision[recall >= t].max(initial=0.) for t in np.linspace(0, 1, 101)])
        output[task] = dict(boxes=total, ap50=float(ap))
    return output


def _model(segment):
    net = (SegmentationModel("yolov8n-seg.yaml", nc=1, verbose=False) if segment
           else DetectionModel("yolov8n.yaml", nc=1, verbose=False))
    net.args = get_cfg()
    net.args.overlap_mask = False
    return net


def _prepare(data, row, size, segment):
    with Image.open(BytesIO(data)) as im:
        w, h = im.size
    objs = [dict(valid=True, attribute="NG", pointList=[dict(x=x*w, y=y*h) for x, y in polygon])
            for polygon in row.get("polygons", [])]
    return prepare(data, [{"step_1": {"result": objs}}], TASKS, size, segment)


def _predict_one(net, raw, row, device, size, segment):
    """Match production inference, including removal of boxes entirely in padding."""
    with Image.open(BytesIO(raw)) as im:
        w, h = im.size
        im.thumbnail((size, size))
        rw, rh = im.size
    x, y = (size-rw)//2, (size-rh)//2
    image, truth, refs = _prepare(raw, row, size, segment)
    det, masks = predict(net, image[None].to(device), np.array([0]), TASKS, size, segment)
    boxes = det[0]
    boxes[:, 2::2].clamp_(x, x+rw)
    boxes[:, 3::2].clamp_(y, y+rh)
    keep = (boxes[:, 4] > boxes[:, 2]) & (boxes[:, 5] > boxes[:, 3])
    kept_masks = masks[0][keep] if segment else None
    return boxes[keep], kept_masks, truth, refs, (w, h, rw, rh, x, y)


def _evaluate(net, items, read, device, size, segment, progress, threshold=None):
    preds, truth, masks, refs = {}, {}, {}, {}
    for i, row in enumerate(items):
        if i % 8 == 0:
            progress()
        preds[i], mask, truth[i], refs[i], _ = _predict_one(net, read(row), row, device, size, segment)
        if segment:
            masks[i] = mask
    result = {"box_ap50": score(preds, truth, 0, TASKS)["NG"]["ap50"]}
    if segment:
        result["mask_ap50"] = score(preds, truth, 0, TASKS, masks, refs)["NG"]["ap50"]
    scores = np.array([float(preds[i][:, 1].max()) if len(preds[i]) else 0. for i in range(len(items))])
    y = np.array([s["label"] == "NG" for s in items])
    if threshold is None:
        threshold = max(np.unique(np.r_[.25, scores[scores > 0]]),
                        key=lambda t: (np.mean(scores[y] >= t)+np.mean(scores[~y] < t), -abs(.25-t)))
    pred = scores >= threshold
    result.update(threshold=float(threshold), accuracy=float(np.mean(pred == y)),
                  recall=float(np.mean(pred[y])), fp=int(pred[~y].sum()), fn=int((~pred[y]).sum()),
                  tn=int((~pred[~y]).sum()), tp=int(pred[y].sum()))
    return result


def fit(samples, read, progress, *, segment, epochs):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    size = 640 if segment else 320
    train, val, test = [[r for r in samples if r["split"] == key] for key in ("train", "val", "test")]
    net = _model(segment).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=.0001)
    rng = np.random.default_rng(42)
    best, history = -1, []
    key = "mask_ap50" if segment else "box_ap50"
    for epoch in range(epochs):
        net.train()
        ids = rng.permutation(len(train))
        for start in range(0, len(ids), 8):
            progress((epoch+start/len(ids))/(epochs+1), f"YOLO {epoch+1}/{epochs}")
            batch = [train[i] for i in ids[start:start+8]]
            images, boxes, masks = zip(*[_prepare(read(s), s, size, segment) for s in batch])
            targets = []
            for i, (b,) in enumerate(boxes):
                xywh = box_convert(b[:, 1:], "xyxy", "cxcywh") / size
                targets.append(torch.cat([torch.full((len(b), 1), i), b[:, :1], xywh], 1))
            t = torch.cat(targets).to(device)
            data = dict(img=torch.stack(images).to(device).float()/255, batch_idx=t[:, 0],
                        cls=t[:, 1:2], bboxes=t[:, 2:])
            if segment:
                data["masks"] = torch.cat([m[0] for m in masks]).to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = net(data)[0].sum() / len(batch)
            if not torch.isfinite(loss):
                raise ValueError("训练损失无效")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 10.)
            optimizer.step()
        schedule.step()
        result = _evaluate(net, val, read, device, size, segment,
                           lambda: progress((epoch+1)/(epochs+1), "验证定位效果"))
        history.append(result)
        if result[key] > best:
            best, chosen = result[key], epoch
            state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(state)
    threshold = history[chosen]["threshold"]
    holdout = _evaluate(net, test, read, device, size, segment,
                        lambda: progress(epochs/(epochs+1), "测试定位效果"), threshold)
    stream = BytesIO()
    torch.save(dict(state_dict=state, size=size, segment=segment, threshold=threshold), stream)
    return stream.getvalue(), dict(selected="segment" if segment else "detect", epoch=chosen+1,
                                   validation=history, test=holdout, device=device)


def load_classifier(path, device):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    size, segment = saved["size"], saved["segment"]
    net = _model(segment)
    net.load_state_dict(saved["state_dict"])
    net.to(device).eval()

    def infer(image_path, params):
        raw = Path(image_path).read_bytes()
        boxes, masks, _, _, (w, h, rw, rh, x, y) = _predict_one(net, raw, {}, device, size, segment)
        threshold = params.get("threshold", saved["threshold"])
        defects = []
        for i, (_, conf, x1, y1, x2, y2) in enumerate(boxes.tolist()):
            if conf < threshold:
                continue
            a, c = np.clip([(x1-x)*w/rw, (x2-x)*w/rw], 0, w).tolist()
            b, d = np.clip([(y1-y)*h/rh, (y2-y)*h/rh], 0, h).tolist()
            if c <= a or d <= b:
                continue
            defect = dict(type="NG", score=conf, bbox=[a, b, c-a, d-b], area_ratio=(c-a)*(d-b)/(w*h))
            if segment:
                import cv2
                contours, _ = cv2.findContours(masks[i].numpy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                defect["polygons"] = [np.clip((cnt[:, 0]*4-[x, y])*[w/rw, h/rh], [0, 0], [w-1, h-1]).tolist()
                                       for cnt in contours if len(cnt) >= 3]
            defects.append(defect)
        return dict(verdict="NG" if defects else "OK", defects=defects, width=w, height=h,
                    score=float(boxes[:, 1].max()) if len(boxes) else 0., threshold=threshold)
    return infer

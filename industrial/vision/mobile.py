"""Offline MobileNet probes. Only the training split may supply annotated crops."""
from io import BytesIO
from pathlib import Path

from ..util import file_sha256


def views(image, roi=None):
    w, h = image.size
    if roi is not None:
        x1, y1, x2, y2 = roi
        side = min(min(w, h), max(min(w, h)*.5, 1.5*(x2-x1)*w, 1.5*(y2-y1)*h))
        x = max(0, min(w-side, (x1+x2)*w/2-side/2))
        y = max(0, min(h-side, (y1+y2)*h/2-side/2))
        return [image.crop((x, y, x+side, y+side))]
    side = max(1, round(min(w, h)*.7))
    return [image.crop((x, y, x+side, y+side))
            for x in (0, (w-side)//2, w-side) for y in (0, h-side)]


def backbone():
    from torchvision.models import mobilenet_v3_large, MobileNet_V3_Large_Weights
    return mobilenet_v3_large(weights=None), MobileNet_V3_Large_Weights.IMAGENET1K_V1


def fit(samples, read, progress):
    import torch
    import numpy as np
    from PIL import Image
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from threadpoolctl import threadpool_limits

    model, weights = backbone()
    path = Path(torch.hub.get_dir()) / "checkpoints" / weights.url.split("/")[-1]
    if not path.is_file() or not file_sha256(path).startswith(path.stem.split("-")[-1]):
        raise ValueError("本机未缓存匹配的 MobileNetV3-Large V1 权重")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    model.classifier = torch.nn.Identity()
    model.to(device).eval()
    transform = weights.transforms()
    local = any(s["roi"] for s in samples)
    processed = 0

    def features(split, use_crops):
        nonlocal processed
        rows = [s for s in samples if s["split"] == split]
        result = []
        for offset in range(0, len(rows), 8):
            progress(.95*processed/len(samples), "提取特征 " + split)
            images, sizes = [], []
            for row in rows[offset:offset+8]:
                with Image.open(BytesIO(read(row))) as src:
                    im = src.convert("RGB")
                patches = views(im, row["roi"]) if use_crops else []
                if split == "train" and row["label"] == "NG" and not row["roi"]:
                    patches = []
                images.extend(transform(view) for view in [im, *patches])
                sizes.append(1 + len(patches))
            with torch.inference_mode():
                encoded = model(torch.stack(images).to(device)).cpu().numpy()
            result.extend(np.split(encoded, np.cumsum(sizes)[:-1]))
            processed += len(sizes)
        return result, np.array([int(row["label"] == "NG") for row in rows])

    def summarize(y, scores, threshold):
        pred = scores >= threshold
        tp = int(pred[y == 1].sum())
        fp = int(pred[y == 0].sum())
        return dict(accuracy=float((pred == y).mean()), recall=tp/int(y.sum()),
                    auc=float(roc_auc_score(y, scores)), tp=tp, fp=fp, fn=int(y.sum())-tp,
                    tn=int((y == 0).sum())-fp, threshold=float(threshold))

    def predict(probe, feats, crop):
        return np.array([probe.predict_proba(f[1:] if crop else f[:1])[:, 1].max() for f in feats])

    train, y = features("train", local)
    val, vy = features("val", local)
    candidates, validation = {}, {}
    for mode in (["full", "crop"] if local else ["full"]):
        crop = mode == "crop"
        subsets = [f[1:] if crop else f[:1] for f in train]
        labels = np.repeat(y, [len(f) for f in subsets])
        if len(np.unique(labels)) < 2:
            raise ValueError("训练集区域缺少正例或对照")
        with threadpool_limits(limits=2, user_api="blas"):
            probe = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)
            probe.fit(np.concatenate(subsets), labels)
        scores = predict(probe, val, crop)
        levels = np.unique(np.r_[.5, scores])
        threshold = max(levels, key=lambda t: (min(np.mean((scores >= t) == vy),
                                                     np.mean(scores[vy == 1] >= t)), -abs(t-.5)))
        validation[mode] = summarize(vy, scores, threshold)
        candidates[mode] = probe
    selected = max(validation, key=lambda k: (min(validation[k]["accuracy"], validation[k]["recall"]),
                                               validation[k]["auc"]))
    test, ty = features("test", selected == "crop")
    probe = candidates[selected]
    threshold = validation[selected]["threshold"]
    # Use the serialized float32 head for the final holdout predictions.
    head = torch.nn.Linear(960, 1)
    head.load_state_dict(dict(weight=torch.from_numpy(probe.coef_), bias=torch.from_numpy(probe.intercept_)))
    with torch.no_grad():
        scores = np.array([head(torch.from_numpy(f[1:] if selected == "crop" else f[:1])).sigmoid().max().item()
                           for f in test])
    model.classifier = head
    stream = BytesIO()
    torch.save(dict(state_dict=model.cpu().state_dict(), threshold=threshold, mode=selected), stream)
    return stream.getvalue(), dict(selected=selected, validation=validation,
                                   test=summarize(ty, scores, threshold), device=device)


def load_classifier(path, device):
    import torch
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model, weights = backbone()
    model.classifier = torch.nn.Linear(960, 1)
    model.load_state_dict(saved["state_dict"])
    model.to(device).eval()
    transform = weights.transforms()

    def infer(image_path, params):
        from PIL import Image
        with Image.open(image_path) as src:
            image = src.convert("RGB")
        inputs = views(image) if saved["mode"] == "crop" else [image]
        with torch.inference_mode():
            score = model(torch.stack([transform(x) for x in inputs]).to(device)).sigmoid().max().item()
        threshold = params.get("threshold", saved["threshold"])
        return dict(verdict="NG" if score >= threshold else "OK", score=score, defects=[],
                    width=image.width, height=image.height, threshold=threshold, mode=saved["mode"])
    return infer


def finetune(samples, read, progress, *, epochs):
    import torch
    import numpy as np
    from PIL import Image
    from sklearn.metrics import roc_auc_score

    model, weights = backbone()
    path = Path(torch.hub.get_dir()) / "checkpoints" / weights.url.split("/")[-1]
    if not path.is_file() or not file_sha256(path).startswith(path.stem.split("-")[-1]):
        raise ValueError("缺少 MobileNetV3-Large V1 权重")
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.classifier = torch.nn.Linear(960, 1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    transform = weights.transforms()
    train, val, test = [[r for r in samples if r["split"] == key] for key in ("train", "val", "test")]

    def batches(rows, title, step):
        for start in range(0, len(rows), 16):
            progress(step, title)
            images, targets = [], []
            for row in rows[start:start+16]:
                with Image.open(BytesIO(read(row))) as im:
                    images.append(transform(im.convert("RGB")))
                targets.append(float(row["label"] == "NG"))
            yield torch.stack(images).to(device), torch.tensor(targets, device=device)

    @torch.no_grad()
    def evaluate(rows, step, threshold=None):
        model.eval()
        scores = np.concatenate([model(x).flatten().sigmoid().cpu().numpy()
                                 for x, _ in batches(rows, "验证" if threshold is None else "测试", step)])
        y = np.array([r["label"] == "NG" for r in rows])
        if threshold is None:
            threshold = max(np.unique(np.r_[.5, scores[scores > 0]]),
                            key=lambda t: (min(np.mean((scores >= t) == y), np.mean(scores[y] >= t)), -abs(t-.5)))
        p = scores >= threshold
        return dict(accuracy=float(np.mean(p == y)), recall=float(p[y].mean()), threshold=float(threshold),
                    auc=float(roc_auc_score(y, scores)), fp=int(p[~y].sum()), fn=int((~p[y]).sum()),
                    tp=int(p[y].sum()), tn=int((~p[~y]).sum()))

    positives = sum(r["label"] == "NG" for r in train)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(train)-positives)/positives, device=device))
    optimizer = torch.optim.AdamW([{"params": model.features.parameters(), "lr": 3e-5},
                                   {"params": model.classifier.parameters(), "lr": .001}])
    best, history = (-1, -1), []
    rng = np.random.default_rng(42)
    for epoch in range(epochs):
        model.train()
        model.features.requires_grad_(False)
        model.features[-(3 if epoch < max(1, epochs//2) else 7):].requires_grad_(True)
        for layer in model.modules():
            if isinstance(layer, torch.nn.BatchNorm2d):
                layer.eval()
        rng.shuffle(train)
        for x, target in batches(train, f"微调 {epoch+1}/{epochs}", epoch/(epochs+1)):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x).flatten(), target)
            if not torch.isfinite(loss):
                raise ValueError("训练损失无效")
            loss.backward()
            optimizer.step()
        row = evaluate(val, (epoch+1)/(epochs+1))
        history.append(row)
        rank = (min(row["accuracy"], row["recall"]), row["auc"])
        if rank > best:
            best, chosen = rank, epoch
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    threshold = history[chosen]["threshold"]
    final = evaluate(test, epochs/(epochs+1), threshold)
    stream = BytesIO()
    torch.save(dict(state_dict=state, mode="full", threshold=threshold), stream)
    return stream.getvalue(), dict(selected="finetune", epoch=chosen+1, validation=history, test=final, device=device)

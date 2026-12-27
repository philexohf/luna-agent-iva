"""Offline, grouped image linear probes. Reads annotation ZIPs, never extracts paths."""

import argparse
from collections import Counter
from io import BytesIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from dataset_profile import archives, load_profile, pairs

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score
from threadpoolctl import threadpool_limits
import torch
from torchvision import models

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _bootstrap import ensure_package_importable

ensure_package_importable()
from luna_industrial.industrial.evaluation import evaluate
from luna_industrial.industrial.project import ProjectStore
from luna_industrial.industrial.runs import RunStore
from luna_industrial.industrial.samples import SampleStore
from luna_industrial.industrial.util import file_sha256, stable_hash

from luna_industrial.industrial.vision.runtime import checkpoint_path, training_device

BACKBONES = {
    "resnet18": models.ResNet18_Weights.IMAGENET1K_V1,
    "mobilenet_v3_large": models.MobileNet_V3_Large_Weights.IMAGENET1K_V1,
}


def read_data(root, cfg, annotations=None):
    parents = {}

    def find(x):
        parents.setdefault(x, x)
        while x != parents[x]:
            parents[x] = parents[parents[x]]
            x = parents[x]
        return x

    rows, seen, hashes = [], {}, []
    counts = Counter()
    for batch, archive in enumerate(archives(root, cfg)):
        for name, group, sha, data, _, docs in pairs(archive, cfg):
            tags = [{x["attribute"] for x in d["step_1"]["result"]} for d in docs]
            with Image.open(BytesIO(data)) as image:
                a = np.asarray(image.convert("L").resize((17, 16)))
            dh = int.from_bytes(np.packbits(a[:, 1:] > a[:, :-1]).tobytes(), "big")
            y = [int(k in tags[0]) if (k in tags[0]) == (k in tags[1]) else -1 for k in cfg["tasks"]]
            counts["paired"] += 1
            if sha in seen:
                old = rows[seen[sha]]
                parents[find(group)] = find(old[0])
                old[1][:] = [v if v == w else -1 for v, w in zip(old[1], y)]
                continue
            for other, previous in hashes:
                if (dh ^ other).bit_count() <= 10 and find(group) != find(previous):
                    parents[find(group)] = find(previous)
                    counts["near_group_merges"] += 1
            hashes.append((dh, group))
            seen[sha] = len(rows)
            if annotations is not None:
                annotations.append(docs)
            rows.append((group, y, data, batch, sha, Path(name).suffix.lower()))
    if not rows:
        raise ValueError("No usable image and annotation pairs. Check the dataset profile.")
    groups = np.unique([find(r[0]) for r in rows], return_inverse=True)[1]
    counts.update(unique=len(rows), groups=len(set(groups)))
    return rows, np.array([r[1] for r in rows]), groups, counts


def split_groups(groups, y, batches):
    # Stratify group assignment on class/batch counts only, never model predictions.
    features = np.column_stack([np.ones(len(groups)), *[col == v for col in y.T for v in (0, 1)],
                                *[batches == i for i in np.unique(batches)]])
    end = 1 + 2*y.shape[1]
    weights = [3] + [2]*(end-1) + [1]*(features.shape[1]-end)
    counts = np.zeros((groups.max() + 1, features.shape[1]))
    np.add.at(counts, groups, features)
    rng = np.random.default_rng(42)
    target = np.array([.70, .15, .15])[:, None]
    best = np.inf
    for _ in range(5000):
        bins = np.split(rng.permutation(len(counts)), [round(len(counts)*.7), round(len(counts)*.85)])
        sizes = np.array([counts[idx].sum(0) for idx in bins])
        if sizes[:, 1:end].min() < 5:
            continue
        cost = np.sum(((sizes / counts.sum(0) - target) ** 2) * weights)
        if cost < best:
            best, chosen = cost, bins
    if not np.isfinite(best):
        raise ValueError("Not enough groups for this split")
    return [np.isin(groups, part) for part in chosen]


@torch.inference_mode()
def extract(name, rows, device):
    weights = BACKBONES[name]
    path = checkpoint_path(torch, weights)
    digest = file_sha256(path)
    net = getattr(models, name)(weights=None)
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    if name == "resnet18":
        net.fc = torch.nn.Identity()
    else:
        net.classifier = torch.nn.Identity()
    net.to(device).eval()
    transform = weights.transforms()
    chunks = []
    for i in range(0, len(rows), 32):
        images = []
        for row in rows[i:i+32]:
            with Image.open(BytesIO(row[2])) as im:
                images.append(transform(im.convert("RGB")))
        chunks.append(net(torch.stack(images).to(device)).cpu().numpy())
    return np.concatenate(chunks), digest


def metrics(y, scores, threshold=.5):
    pred = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel().tolist()
    return dict(tn=tn, fp=fp, fn=fn, tp=tp, accuracy=float(np.mean(y == pred)),
                recall=tp / (tp + fn), specificity=tn / (tn + fp),
                balanced=float(balanced_accuracy_score(y, pred)), auc=float(roc_auc_score(y, scores)))


def train(x, y, groups, train_mask, val_mask):
    curve = []
    for fraction in (.25, .50, .75, 1.):
        values = []
        for seed in range(5 if fraction < 1 else 1):
            order = np.random.default_rng(seed).permutation(np.unique(groups[train_mask]))
            subset = train_mask & np.isin(groups, order[:round(len(order)*fraction)])
            if len(np.unique(y[subset])) < 2:
                if fraction < 1:
                    continue
                raise ValueError("Single class training set")
            clf = LogisticRegression(C=1, class_weight="balanced", max_iter=2000)
            clf.fit(x[subset], y[subset])
            result = metrics(y[val_mask], clf.predict_proba(x[val_mask])[:, 1])
            values.append([subset.sum(), result["balanced"], result["auc"], result["recall"]])
        if not values:
            continue
        curve.append(dict(fraction=fraction, mean=np.mean(values, axis=0).tolist(),
                          sd=np.std(values, axis=0).tolist()))
    return clf, curve, result


def check_luna(rows, indices, y, scores, name, digest, device, threshold=.5):
    with TemporaryDirectory() as temp:
        projects = ProjectStore(Path(temp))
        pid = projects.create("offline_validation").id
        store = SampleStore(projects, pid, "default")
        runs = RunStore(projects)
        labels, manifest, results = {}, [], []
        for i, score in zip(indices, scores):
            rel = f"case_{i:04}{rows[i][5]}"
            item = store.archive(rel, rows[i][2]).manifest()
            assert item["sha256"] == rows[i][4]
            labels[rel] = "NG" if y[i] else "OK"
            manifest.append(item)
            results.append({**item, "verdict": "NG" if score >= threshold else "OK", "score": float(score)})
        meta = dict(model_id=name, model_hash=digest, input_manifest=manifest,
                    input_hash=stable_hash(manifest), params={"threshold": threshold}, device=device)
        run = runs.finish(pid, runs.create_pending(pid, meta), results)
        m = evaluate(projects, run, labels, "regression", "default",
                     bindings={x["file"]: x["sha256"] for x in manifest})
        ref = metrics(y[indices], scores, threshold)
        if m["matched"] != len(indices) or any(ref[k] != m[k] for k in ("tn", "fp", "fn", "tp")):
            raise ValueError("Evaluation mismatch")
        return ref


def main(root, out):
    cfg = load_profile(root)
    tasks = tuple(cfg["tasks"])
    torch.set_num_threads(4)
    device = training_device(torch)
    rows, labels, groups, counts = read_data(root, cfg)
    masks = split_groups(groups, labels, np.array([r[3] for r in rows]))
    assert np.all(np.sum(masks, axis=0) == 1)
    print(counts, device, flush=True)
    out.mkdir(parents=True, exist_ok=True)
    report = dict(counts=counts, device=device, tasks={}, curve_columns=["images", "balanced", "auc", "recall"])
    probes = {}
    for name in BACKBONES:
        print("Extracting", name, flush=True)
        x, digest = extract(name, rows, device)
        for j, task in enumerate(tasks):
            y = labels[:, j]
            tr, va, te = [mask & (y >= 0) for mask in masks]
            task_result = report["tasks"].setdefault(task, dict(models={}, splits=[
                dict(n=int(m.sum()), positive=int(y[m].sum()), groups=len(set(groups[m])),
                     positive_groups=len(set(groups[m & (y == 1)]))) for m in (tr, va, te)]))
            clf, curve, val = train(x, y, groups, tr, va)
            probes[task, name] = (clf, x, digest)
            task_result["models"][name] = dict(validation=val, curve=curve)
            print(task, name, "validation", val, flush=True)
    for j, task in enumerate(tasks):
        item = report["tasks"][task]
        name = max(item["models"], key=lambda n: item["models"][n]["validation"]["balanced"])
        clf, x, digest = probes[task, name]
        y = labels[:, j]
        idx = np.flatnonzero(masks[2] & (y >= 0))
        scores = clf.predict_proba(x[idx])[:, 1]
        model_hash = stable_hash([digest, clf.coef_.tolist(), clf.intercept_.tolist()])
        result = check_luna(rows, idx, y, scores, name, model_hash, device)
        item.update(selected=name, test=result, luna_verified=True, model_hash=model_hash)
        # Fine-tuning always starts from MobileNet, even if ResNet won validation.
        backbone = "mobilenet_v3_large"
        clf, _, digest = probes[task, backbone]
        np.savez(out / f"probe_{j}.npz", backbone=backbone, checkpoint_sha256=digest,
                 task=task, coef=clf.coef_, intercept=clf.intercept_, threshold=.5)
        print(task, name, item["splits"], result, flush=True)
    (out / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=2, user_api="blas"):
        main(args.root, args.out)

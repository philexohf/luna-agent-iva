"""Run Luna training in an isolated temporary project. Retain only metrics and weights."""
import argparse
from dataset_profile import load_profile
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from vision_baseline import (read_data, split_groups, stable_hash, ProjectStore, RunStore)
from luna_industrial.engine.jobs import JobManager
from luna_industrial.industrial.training import TrainingService
from luna_industrial.industrial.vision.models import VisionModelRegistry
from luna_industrial.industrial.vision.runner import VisionRunner


def largest_box(doc, task):
    boxes = []
    for item in doc["step_1"]["result"]:
        if item["attribute"] != task or not item.get("valid") or len(item["pointList"]) < 3:
            continue
        points = np.clip([[p["x"]/doc["width"], p["y"]/doc["height"]] for p in item["pointList"]], 0, 1)
        lo, hi = points.min(0), points.max(0)
        if (hi > lo).all():
            boxes.append([*lo.tolist(), *hi.tolist()])
    return max(boxes, key=lambda b: (b[2]-b[0])*(b[3]-b[1]), default=None)


def main(root, out, split_report, smoke=False):
    cfg = load_profile(root)
    tasks = tuple(cfg["tasks"])
    torch.set_num_threads(4)
    docs = []
    rows, labels, groups, _ = read_data(root, cfg, docs)
    masks = split_groups(groups, labels, np.array([r[3] for r in rows]))
    fingerprint = stable_hash([[rows[i][4] for i in np.flatnonzero(m)] for m in masks])
    assert fingerprint == json.loads(split_report.read_bytes())["split_hash"]
    splits = np.array(["train", "val", "test"])[np.argmax(masks, axis=0)]
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as temp:
        projects = ProjectStore(temp)
        pid = projects.create("offline_training").id
        service = TrainingService(projects, pid, "default")
        jobs = JobManager(max_workers=1)
        try:
            if smoke:
                return smoke_test(tasks, rows, docs, masks, labels, groups, projects, pid, service, jobs, out)
            print("Archiving", len(rows), flush=True)
            ids = [service.store.archive(f"img_{i}{rows[i][5]}", row[2]).id for i, row in enumerate(rows)]
            results = []
            for j, task in enumerate(tasks):
                entries = []
                for i in np.flatnonzero(labels[:, j] >= 0):
                    positive = labels[i, j] == 1
                    box = largest_box(docs[i][0], task) if positive and splits[i] == "train" else None
                    entries.append(dict(sample_id=ids[i], split=str(splits[i]), group=str(groups[i]),
                                        label="NG" if positive else "OK", roi=box))
                dataset = service.create(task, entries)
                print(task, dataset["counts"], flush=True)
                job = service.submit(jobs, dataset["id"], "default")
                finished = jobs.wait(job.id, timeout=3600)
                if finished.status != "succeeded":
                    raise RuntimeError(finished.error)
                record = finished.result
                model = service.register(record["id"])
                runner = VisionRunner(projects, RunStore(projects), VisionModelRegistry(temp))
                files = []
                for i in np.flatnonzero((labels[:, j] >= 0) & masks[2]):
                    path = service.store.workspace / f"img_{i}{rows[i][5]}"
                    path.write_bytes(rows[i][2])
                    files.append(path.name)
                rid = runner.run(project_id=pid, images=files, model_id=model.id, device="auto")
                summary = runner.get_run(rid)
                confusion = dict(tp=0, fp=0, tn=0, fn=0)
                for item in summary.results:
                    i = int(Path(item["file"]).stem.split("_")[1])
                    actual = item["verdict"] == "NG"
                    confusion[("t" if actual == labels[i, j] else "f") + ("p" if actual else "n")] += 1
                if len(summary.results) != len(files) or any(record["metrics"]["test"][k] != v
                                                            for k, v in confusion.items()):
                    raise ValueError("Runner predictions differ from training")
                shutil.copyfile(model.path, out / f"classifier_{j}.pt")
                results.append(dict(dataset=dataset, training=record, model_id=model.id, runner=confusion))
                print(task, record["metrics"], flush=True)
                (out/"metrics.json").write_text(json.dumps(dict(split_hash=fingerprint, results=results),
                                                           ensure_ascii=False, indent=2), encoding="utf8")
        finally:
            jobs.shutdown()


def smoke_test(tasks, rows, docs, masks, labels, groups, projects, pid, service, jobs, out):
    from vision_review import polygons
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    entries, test = [], {}
    for split, mask, count in zip(("train", "val", "test"), masks, (48, 12, 12)):
        for target in (0, 1):
            candidates = np.flatnonzero(mask & (labels[:, 0] == target))
            if len(candidates) < count:
                raise ValueError(f"Smoke test requires {count} samples per class in {split} for {tasks[0]}")
            for i in rng.choice(candidates, count, replace=False):
                doc = docs[i][0]
                regions = [np.clip(np.array(poly)/[doc["width"], doc["height"]], 0, 1).tolist()
                           for poly in polygons(doc).get(tasks[0], [])]
                name = f"img_{i}{rows[i][5]}"
                (service.store.workspace / name).write_bytes(rows[i][2])
                entries.append(dict(file=name, group=str(groups[i]), split=split,
                                    label="NG" if target else "OK", polygons=regions))
                if split == "test":
                    test[name] = target
    dataset = service.create(tasks[0], entries)
    results = {}
    for backend, epochs in (("finetune", 2), ("detect", 3), ("segment", 3)):
        print(backend, dataset["counts"], flush=True)
        job = service.submit(jobs, dataset["id"], "default", backend, epochs)
        job = jobs.wait(job.id, timeout=3600)
        if job.status != "succeeded":
            raise RuntimeError(job.error)
        record = job.result
        model = service.register(record["id"])
        runner = VisionRunner(projects, RunStore(projects), VisionModelRegistry(service.store.workspace.parent.parent))
        rid = runner.run(project_id=pid, images=list(test), model_id=model.id, device="auto")
        run = runner.get_run(rid)
        assert len(run.results) == len(test)
        confusion = dict(tp=0, fp=0, tn=0, fn=0)
        for row in run.results:
            pred = row["verdict"] == "NG"
            confusion[("t" if pred == test[row["file"]] else "f") + ("p" if pred else "n")] += 1
        print(record["metrics"]["test"], confusion, flush=True)
        assert all(record["metrics"]["test"][k] == v for k,v in confusion.items())
        assert len(runner.overlay(rid)) == len(test)
        results[backend] = dict(training=record, reloaded=confusion)
        (out / "smoke.json").write_text(json.dumps(results, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("root", "out", "split_report"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--smoke", action="store_true")
    main(**vars(parser.parse_args()))

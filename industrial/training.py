"""Project-scoped, offline binary image training and immutable evidence."""
import hashlib
import re
import threading
from dataclasses import asdict, dataclass

from .evaluation import norm_verdict
from .samples import SampleStore, publish_once
from .util import canonical_json, file_sha256, now_iso, read_json, resolve_within, stable_hash
from .vision.models import VisionModel, VisionModelRegistry


_register_lock = threading.Lock()


@dataclass(frozen=True)
class Backend:
    framework: str
    epochs: int
    spatial: bool = False


BACKENDS = {
    "probe": Backend("mobile_binary", 1),
    "finetune": Backend("mobile_binary", 8),
    "detect": Backend("local_yolo", 20, True),
    "segment": Backend("local_yolo", 12, True),
}


def validate_polygons(shapes):
    if not isinstance(shapes, list):
        raise ValueError("polygons 应为多边形数组")
    for shape in shapes:
        if not isinstance(shape, list) or len(shape) < 3:
            raise ValueError("多边形至少需要三个点")
        for point in shape:
            if not isinstance(point, list) or len(point) != 2 or not all(
                    type(v) in (int, float) and 0 <= v <= 1 for v in point):
                raise ValueError("多边形坐标必须是归一化 [x,y]")
        if abs(sum(a[0]*b[1]-b[0]*a[1] for a,b in zip(shape, shape[1:]+shape[:1]))) < 1e-12:
            raise ValueError("多边形面积为零")
    return shapes


@dataclass(frozen=True)
class DatasetRecord:
    project_id: str
    name: str
    samples: list
    counts: dict


@dataclass(frozen=True)
class TrainingRecord:
    project_id: str
    dataset_id: str
    job_id: str
    checkpoint_sha256: str
    metrics: dict
    created_at: str
    backend: str
    epochs: int


class TrainingService:
    def __init__(self, projects, pid, uid):
        self.store = SampleStore(projects, pid, uid)
        self.root = self.store.workspace.parent / "training"
        self.pid = pid
        self.uid = uid

    def _get(self, kind, key):
        if not isinstance(key, str) or not re.fullmatch(kind + "_[0-9a-f]{64}", key):
            raise ValueError("无效记录 ID")
        data = read_json(self.root / (key + ".json"))
        if not isinstance(data, dict) or data.get("project_id") != self.pid or kind + "_" + stable_hash(data) != key:
            raise ValueError("记录缺失或校验失败")
        return dict(id=key, **data)

    def _save(self, kind, record):
        body = asdict(record)
        key = kind + "_" + stable_hash(body)
        publish_once(self.root / (key + ".json"), canonical_json(body).encode())
        return self._get(kind, key)

    def history(self, jobs=None):
        result = {"active": []}
        if jobs is not None:
            result["active"] = [job.to_dict() for job in jobs.list(
                owner=self.uid, kind="training", metadata={"project_id": self.pid},
                active_only=True, limit=None)]
        for kind in ("dataset", "training"):
            paths = sorted(self.root.glob(kind + "_*.json"), key=lambda p: p.stat().st_mtime_ns, reverse=True)
            result[kind] = [{k: v for k, v in self._get(kind, p.stem).items() if k != "samples"}
                            for p in paths[:20]]
        models = self.models()
        result["models"] = [m.id for m in models]
        result["model_details"] = [dict(id=m.id, name=m.name, framework=m.framework, available=m.available(),
                                        training_id=m.input_spec["training_id"]) for m in models]
        return result

    def from_file(self, path):
        if not isinstance(path, str) or not path.lower().endswith(".json"):
            raise ValueError("请指定工作区数据集 JSON")
        manifest = read_json(resolve_within(self.store.workspace, path))
        if not isinstance(manifest, dict):
            raise ValueError("请指定工作区数据集 JSON")
        return self.create(manifest.get("name"), manifest.get("samples"))

    def create(self, name, samples):
        if not isinstance(name, str) or not name.strip() or not isinstance(samples, list) or not samples:
            raise ValueError("数据集需要名称和非空样本列表")
        counts = {key: {"OK": 0, "NG": 0} for key in ("train", "val", "test")}
        rows, groups, hashes = [], {}, set()
        for item in samples:
            if not isinstance(item, dict):
                raise ValueError("样本格式错误")
            split, group = item.get("split"), item.get("group")
            if not isinstance(split, str) or split not in counts or not isinstance(group, str) or not group.strip():
                raise ValueError("请指定 train/val/test 和非空分组")
            group = stable_hash([self.pid, group.strip()])
            if groups.setdefault(group, split) != split:
                raise ValueError("同一分组不能跨集合")
            try:
                label = norm_verdict(item.get("label"))
            except ValueError as exc:
                raise ValueError(f"第 {len(rows) + 1} 条样本 label 无效: {item.get('label')!r}（应为 ok/ng）") from exc
            shapes = validate_polygons(item.get("polygons", []))
            if shapes and label != "NG":
                raise ValueError("OK 图片不能含目标多边形")
            box = item.get("roi")
            if box is not None and not (split == "train" and label == "NG" and isinstance(box, list)
                                        and len(box) == 4 and all(type(v) in (int, float) for v in box)
                                        and 0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1):
                raise ValueError("仅训练集 NG 可提供归一化 xyxy 区域")
            if item.get("sample_id") and isinstance(item["sample_id"], str):
                rec = self.store.get(item["sample_id"])
            else:
                if not isinstance(item.get("file"), str):
                    raise ValueError("缺少工作区文件路径或样本 ID")
                path = resolve_within(self.store.workspace, item["file"])
                if not path.is_file():
                    raise ValueError("样本文件不存在")
                rec = self.store.archive(path.relative_to(self.store.workspace).as_posix(), path.read_bytes())
            if rec.sha256 in hashes:
                raise ValueError("数据集中存在重复图片")
            hashes.add(rec.sha256)
            counts[split][label] += 1
            row = dict(**rec.manifest(), split=split, group=group, label=label, roi=box)
            if shapes:
                row["polygons"] = shapes
            rows.append(row)
        if not all(min(v.values()) > 0 for v in counts.values()):
            raise ValueError("每个集合均需 OK 和 NG 样本")
        rows.sort(key=lambda r: r["sha256"])
        record = self._save("dataset", DatasetRecord(self.pid, name.strip(), rows, counts))
        return {k: v for k, v in record.items() if k != "samples"}

    def submit(self, jobs, key, uid, backend="probe", epochs=None):
        if uid != self.uid:
            raise ValueError("训练任务归属不匹配")
        dataset = self._get("dataset", key)
        if not isinstance(backend, str) or backend not in BACKENDS:
            raise ValueError("未知训练后端")
        spec = BACKENDS[backend]
        epochs = spec.epochs if epochs is None else epochs
        if type(epochs) is not int or not 1 <= epochs <= 100 or (backend == "probe" and epochs != 1):
            raise ValueError("训练轮次应为 1 至 100，线性分类只支持 1 轮")
        if spec.spatial and any(r["label"] == "NG" and not r.get("polygons") for r in dataset["samples"]):
            raise ValueError("检测和分割要求三个集合中的全部 NG 图片都有 polygons")
        return jobs.submit(lambda ctx: self.train(ctx, dataset, backend, epochs), owner=uid, kind="training", reuse_active=True,
                           metadata={"project_id": self.pid, "dataset_id": key, "backend": backend, "epochs": epochs})

    def train(self, ctx, dataset, backend, epochs):
        from .vision import mobile

        def progress(value, message):
            if ctx.cancel_event.is_set():
                raise ValueError("训练已取消")
            ctx.update(value, message)

        args = dataset["samples"], self.store.read, progress
        if backend == "probe":
            weights, metrics = mobile.fit(*args)
        elif backend == "finetune":
            weights, metrics = mobile.finetune(*args, epochs=epochs)
        else:
            from .vision import spatial
            weights, metrics = spatial.fit(*args, segment=backend == "segment", epochs=epochs)
        ctx.begin_commit("正在保存和校验候选模型")
        digest = hashlib.sha256(weights).hexdigest()
        path = self.root / "weights" / (digest + ".pt")
        publish_once(path, weights)
        if file_sha256(path) != digest:
            raise ValueError("模型权重校验失败")
        return self._save("training", TrainingRecord(self.pid, dataset["id"], ctx.job_id,
                                                      digest, metrics, now_iso(), backend, epochs))

    def models(self):
        registry = VisionModelRegistry(self.root)
        return [registry.get(key) for key in registry.ids() if key.startswith("trained_")]

    def verify_training(self, key):
        """Resolve the complete immutable evidence shared by registration and recovery."""
        record = self._get("training", key)
        dataset = self._get("dataset", record["dataset_id"])
        digest = record.get("checkpoint_sha256")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("训练权重摘要非法")
        path = self.root / "weights" / (digest + ".pt")
        if not path.is_file() or file_sha256(path) != digest:
            raise ValueError("训练权重不可用")
        self.store.verify_sources(dataset["samples"])
        return record, dataset, path

    def register(self, key):
        record, dataset, path = self.verify_training(key)
        digest = record["checkpoint_sha256"]
        model = VisionModel(id="trained_" + key[9:], name=dataset["name"], framework=BACKENDS[record.get("backend", "probe")].framework,
                            path=str(path), sha256=digest,
                            input_spec={"training_id": key, "dataset_id": dataset["id"]})
        with _register_lock:
            return VisionModelRegistry(self.root).upsert_model(model)

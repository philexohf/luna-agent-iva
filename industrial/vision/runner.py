"""确定性视觉推理执行器：写 RunRecord、生成叠加图、计算指标。"""

from __future__ import annotations

import re
import threading
from io import BytesIO
from pathlib import Path
from typing import Any

from ..evaluation import evaluate, norm_verdict, sample_path
from ..samples import SampleStore
from ..strategy_plugins import StrategyPlugins
from ..project import ProjectStore
from ..solution import SolutionVersion
from ..runs import RunRecord, RunStore
from .imaging import image_quality
from ..util import (
    atomic_write_json,
    canonical_json,
    file_sha256,
    resolve_within,
    safe_segment,
    stable_hash,
)
from .models import VisionModel, VisionModelRegistry
from .overlay import draw_overlay, overlay_filename

PARAM_DEFAULTS: dict[str, Any] = {
    "score_threshold": 0.5,
    "min_area": 16,
    "dark_threshold": 40.0,
    "bright_threshold": 215.0,
    "area_ratio_threshold": 0.02,
    "pixel_ratio_threshold": 0.02,
}

ULTRALYTICS_PARAM_DEFAULTS: dict[str, Any] = {
    "conf": 0.25,
    "iou": 0.45,
    "imgsz": 640,
    "max_det": 300,
}

ULTRALYTICS_FRAMEWORKS = {"ultralytics", "yolo", "yolov8", "yolov11", "yolov12"}

ALLOWED_IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
MAX_IMAGES_PER_RUN = 500


class VisionError(ValueError):
    pass


def _is_ultralytics(framework: str | None) -> bool:
    return str(framework or "").strip().lower() in ULTRALYTICS_FRAMEWORKS


def normalize_params(params: dict[str, Any] | None, framework: str | None = None) -> dict[str, Any]:
    if params is None:
        params = {}
    if not isinstance(params, dict):
        raise VisionError("参数错误: params 应为对象")
    if framework in {"mobile_binary", "local_yolo"}:
        value = params.get("threshold", .5)
        if set(params) - {"threshold"} or type(value) not in (int, float) or not 0 < value <= 1:
            raise VisionError("分类阈值 threshold 应在 (0, 1] 内")
        return dict(params)
    if _is_ultralytics(framework):
        unknown = set(params) - set(ULTRALYTICS_PARAM_DEFAULTS)
        if unknown:
            raise VisionError(f"参数错误: 未知 YOLO 参数 {sorted(unknown)}，支持: {sorted(ULTRALYTICS_PARAM_DEFAULTS)}")
        merged = {**ULTRALYTICS_PARAM_DEFAULTS, **params}
        for key in ("conf", "iou"):
            value = merged[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not (0 < float(value) <= 1):
                raise VisionError(f"参数错误: {key} 应在 (0, 1] 内")
            merged[key] = float(value)
        for key, low, high in (("imgsz", 32, 4096), ("max_det", 1, 3000)):
            value = merged[key]
            if isinstance(value, bool) or not isinstance(value, int) or not (low <= value <= high):
                raise VisionError(f"参数错误: {key} 应为 {low}..{high} 的整数")
        return merged
    unknown = set(params) - set(PARAM_DEFAULTS)
    if unknown:
        raise VisionError(f"参数错误: 未知视觉参数 {sorted(unknown)}，支持: {sorted(PARAM_DEFAULTS)}")
    merged = {**PARAM_DEFAULTS, **params}
    for key in ("score_threshold", "area_ratio_threshold", "pixel_ratio_threshold"):
        value = merged[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not (0 < float(value) <= 1):
            raise VisionError(f"参数错误: {key} 应在 (0, 1] 内")
    if isinstance(merged["min_area"], bool) or not isinstance(merged["min_area"], int) or merged["min_area"] < 1:
        raise VisionError("参数错误: min_area 应为 >=1 的整数")
    for key in ("dark_threshold", "bright_threshold"):
        value = merged[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not (0 <= float(value) <= 255):
            raise VisionError(f"参数错误: {key} 应在 [0, 255] 内")
    if float(merged["dark_threshold"]) >= float(merged["bright_threshold"]):
        raise VisionError("参数错误: dark_threshold 必须小于 bright_threshold")
    merged["score_threshold"] = float(merged["score_threshold"])
    merged["min_area"] = int(merged["min_area"])
    merged["dark_threshold"] = float(merged["dark_threshold"])
    merged["bright_threshold"] = float(merged["bright_threshold"])
    merged["area_ratio_threshold"] = float(merged["area_ratio_threshold"])
    merged["pixel_ratio_threshold"] = float(merged["pixel_ratio_threshold"])
    return merged


def _patch_aattn_forward() -> None:
    """兼容 YOLOv12 源码版权重的 AAttn(qk+v) 与 ultralytics 发行版(qkv) 两种实现。"""
    try:
        from ultralytics.nn.modules.block import AAttn  # type: ignore
    except Exception:  # noqa: BLE001
        return
    if getattr(AAttn, "_luna_aattn_patched", False):
        return
    original = AAttn.forward

    def compatible(self, x):
        if hasattr(self, "qkv"):
            return original(self, x)
        B, C, H, W = x.shape
        N = H * W
        qk = self.qk(x).flatten(2).transpose(1, 2)
        v = self.v(x).flatten(2).transpose(1, 2)
        if self.area > 1:
            qk = qk.reshape(B * self.area, N // self.area, C * 2)
            v = v.reshape(B * self.area, N // self.area, C)
            B, N, _ = qk.shape
        q, k = (
            qk.view(B, N, self.num_heads, self.head_dim * 2)
            .permute(0, 2, 3, 1)
            .split([self.head_dim, self.head_dim], dim=2)
        )
        v = v.view(B, N, self.num_heads, self.head_dim).permute(0, 2, 3, 1)
        attn = (q.transpose(-2, -1) @ k) * (self.head_dim ** -0.5)
        attn = attn.softmax(dim=-1)
        x = v @ attn.transpose(-2, -1)
        x = x.permute(0, 3, 1, 2)
        v = v.permute(0, 3, 1, 2)
        if self.area > 1:
            x = x.reshape(B // self.area, N * self.area, C)
            v = v.reshape(B // self.area, N * self.area, C)
            B, N, _ = x.shape
        x = x.reshape(B, H, W, C).permute(0, 3, 1, 2).contiguous()
        v = v.reshape(B, H, W, C).permute(0, 3, 1, 2).contiguous()
        x = x + self.pe(v)
        return self.proj(x)

    AAttn.forward = compatible
    AAttn._luna_aattn_patched = True



def _detect_builtin(image_path: Path, params: dict[str, Any]) -> dict[str, Any]:
    from PIL import Image
    import numpy as np

    with Image.open(image_path) as img:
        rgb = img.convert("RGB")
        orig_w, orig_h = rgb.size
        scale = 1.0
        if max(orig_w, orig_h) > 512:
            scale = 512.0 / max(orig_w, orig_h)
            rgb = rgb.resize((max(1, int(orig_w * scale)), max(1, int(orig_h * scale))), Image.BILINEAR)
        gray = np.asarray(rgb.convert("L"), dtype=np.float32)

    h, w = gray.shape
    mask = (gray < params["dark_threshold"]) | (gray > params["bright_threshold"])
    visited = np.zeros_like(mask, dtype=bool)
    components: list[tuple[int, int, int, int, int, list[tuple[int, int]]]] = []
    ys, xs = np.nonzero(mask)
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if visited[y0, x0]:
            continue
        visited[y0, x0] = True
        stack = [(y0, x0)]
        pixels: list[tuple[int, int]] = []
        minx = maxx = x0
        miny = maxy = y0
        while stack:
            y, x = stack.pop()
            pixels.append((y, x))
            if x < minx:
                minx = x
            if x > maxx:
                maxx = x
            if y < miny:
                miny = y
            if y > maxy:
                maxy = y
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not visited[ny, nx]:
                    visited[ny, nx] = True
                    stack.append((ny, nx))
        components.append((len(pixels), miny, minx, maxx - minx + 1, maxy - miny + 1, pixels))

    min_area = params["min_area"]
    kept = [c for c in components if c[0] >= min_area]
    kept.sort(key=lambda c: (c[1], c[2], -c[0]))
    total = float(w * h) or 1.0
    anomaly_ratio = float(np.count_nonzero(mask)) / total
    inv = (1.0 / scale) if scale else 1.0
    defects: list[dict[str, Any]] = []
    max_area_ratio = 0.0
    image_mean = float(gray.mean())
    for area, y, x, bw, bh, pixels in kept:
        vals = [float(gray[py, px]) for py, px in pixels]
        mean_val = sum(vals) / len(vals) if vals else image_mean
        defect_type = "dark" if mean_val < image_mean else "bright"
        area_ratio = float(area) / total
        max_area_ratio = max(max_area_ratio, area_ratio)
        defects.append({
            "type": defect_type,
            "bbox": [
                int(round(x * inv)),
                int(round(y * inv)),
                max(1, int(round(bw * inv))),
                max(1, int(round(bh * inv))),
            ],
            "score": round(min(1.0, area_ratio / params["area_ratio_threshold"]), 4),
            "area_ratio": round(area_ratio, 6),
        })
    score = 0.5 * min(1.0, max_area_ratio / params["area_ratio_threshold"]) + 0.5 * min(
        1.0, anomaly_ratio / params["pixel_ratio_threshold"]
    )
    score = round(min(1.0, score), 4)
    verdict = "NG" if (score >= params["score_threshold"] or bool(defects)) else "OK"
    return {
        "score": score,
        "verdict": verdict,
        "defects": defects,
        "width": orig_w,
        "height": orig_h,
        "anomaly_ratio": round(anomaly_ratio, 6),
    }


def matches_evidence(run: RunRecord, project_id: str, version: SolutionVersion, model_id: str,
                     model_hash: str, params: dict[str, Any]) -> bool:
    """Only a complete run of the exact release configuration counts as evidence."""
    return bool(
        run.status == "succeeded" and run.project_id == project_id
        and run.solution_id == version.solution_id and run.solution_version == version.version
        and run.spec_hash == version.spec_hash == stable_hash(version.spec)
        and run.model_id == model_id and model_hash and run.model_hash == model_hash
        and run.params == params and run.input_manifest
        and run.input_hash == stable_hash(run.input_manifest)
        and len(run.results) == len(run.input_manifest)
        and all(src.get("file") and src.get("sha256") and src["file"] == result.get("file")
                and src["sha256"] == result.get("sha256") and result.get("verdict") in ("OK", "NG")
                for src, result in zip(run.input_manifest, run.results))
    )


def project_model(registry, projects, project_id, user_id, model_id):
    """Resolve project training artifacts in the same registry for inference and verification."""
    if re.fullmatch(r"trained_[0-9a-f]{64}", model_id):
        root = projects.workspace(project_id, owner=user_id).parent / "training"
        return VisionModelRegistry(root).get(model_id)
    return registry.get(model_id)


def verified_run(runs: RunStore, registry: VisionModelRegistry, project_id: str, version: SolutionVersion,
                 user_id: str, default_model: str = "builtin-anomaly-v1",
                 images: list[str] | None = None, *, run_id: str | None = None,
                 required_files: set[str] | None = None) -> RunRecord | None:
    spec = version.spec
    cfg = spec.get("model") if isinstance(spec.get("model"), dict) else {}
    try:
        model = project_model(registry, runs.projects, project_id, user_id, str(cfg.get("id") or default_model))
        if not model.available():
            return None
        params = normalize_params(spec.get("params"), model.framework)
        digest = model.model_hash()
    except (KeyError, ValueError, TypeError, OSError):
        return None
    workspace = runs.projects.workspace(project_id, owner=user_id)
    selected = sorted(images) if images is not None else None
    for run in runs.iter_recent(project_id, user_id=user_id):
        if run_id is not None and run.id != run_id:
            continue
        if not matches_evidence(run, project_id, version, model.id, digest, params):
            continue
        if required_files and not required_files.issubset(item["file"] for item in run.input_manifest):
            continue
        if selected is not None and selected != [item["file"] for item in run.input_manifest]:
            continue
        try:
            if all(file_sha256(resolve_within(workspace, item["file"])) == item["sha256"]
                   for item in run.input_manifest):
                return run
        except (ValueError, OSError):
            continue
    return None


class VisionRunner:
    def __init__(self, projects: ProjectStore, runs: RunStore, registry: VisionModelRegistry):
        self.projects = projects
        self.runs = runs
        self.registry = registry
        self.strategies = StrategyPlugins()
        self._yolo_cache: dict[str, Any] = {}
        self._yolo_lock = threading.Lock()
        self._classifier = None
        self._classifier_lock = threading.Lock()

    def models(self) -> list[dict[str, Any]]:
        return self.registry.list_models()

    def _resolve_images(self, project_id: str, images: list[str], user_id: str) -> tuple[Path, list[dict[str, Any]]]:
        if not isinstance(images, list) or not images:
            raise VisionError("参数错误: images 必须是非空数组")
        if len(images) > MAX_IMAGES_PER_RUN:
            raise VisionError(f"参数错误: 单次最多 {MAX_IMAGES_PER_RUN} 张图")
        workspace = self.projects.workspace(project_id, owner=user_id)
        samples = SampleStore(self.projects, project_id, user_id)
        manifest: dict[str, dict[str, Any]] = {}
        for raw in images:
            if not isinstance(raw, str) or not raw.strip():
                raise VisionError("参数错误: images 元素应为非空字符串")
            raw_path = Path(raw)
            try:
                if raw_path.is_absolute():
                    resolved = raw_path.resolve()
                    resolved.relative_to(workspace.resolve())
                else:
                    resolved = resolve_within(workspace, raw)
            except ValueError as exc:
                raise VisionError(f"安全拒绝: 图片路径越出项目工作区: {raw}") from exc
            if resolved.suffix.lower() not in ALLOWED_IMAGE_SUFFIXES:
                raise VisionError(f"参数错误: 不支持的图片格式: {resolved.suffix}")
            if not resolved.is_file():
                raise VisionError(f"参数错误: 图片不存在: {raw}")
            rel = resolved.relative_to(workspace.resolve()).as_posix()
            try:
                manifest[rel] = samples.archive(rel, resolved.read_bytes()).manifest()
            except (ValueError, OSError, KeyError) as exc:
                raise VisionError(f"无法归档样本 {rel}: {exc}") from exc
        ordered = [manifest[key] for key in sorted(manifest)]
        return workspace, ordered

    def _load_yolo(self, model: VisionModel) -> Any:
        try:
            import ultralytics  # type: ignore  # noqa: F401
        except ImportError as exc:
            raise VisionError("参数错误: 未安装 ultralytics，请执行 pip install ultralytics") from exc
        path = str(Path(model.path).resolve())
        key = f"{path}:{model.model_hash()}"
        with self._yolo_lock:
            cached = self._yolo_cache.get(key)
            if cached is not None:
                return cached
            _patch_aattn_forward()
            from ultralytics import YOLO  # type: ignore

            yolo = YOLO(path)
            self._yolo_cache[key] = yolo
            return yolo

    def _run_ultralytics(
        self,
        model: VisionModel,
        image_path: Path,
        params: dict[str, Any],
        device: str = "cpu",
    ) -> dict[str, Any]:
        from PIL import Image

        yolo = self._load_yolo(model)
        with Image.open(image_path) as img:
            orig_w, orig_h = img.size
        pred_kwargs: dict[str, Any] = {
            "source": str(image_path),
            "conf": float(params["conf"]),
            "iou": float(params["iou"]),
            "imgsz": int(params["imgsz"]),
            "max_det": int(params["max_det"]),
            "verbose": False,
        }
        dev = str(device or "cpu").strip()
        if dev and dev.lower() not in ("auto", "none"):
            pred_kwargs["device"] = dev
        results = yolo.predict(**pred_kwargs)
        result = results[0] if results else None
        boxes = getattr(result, "boxes", None) if result is not None else None
        names = getattr(yolo, "names", {}) or {}
        defects: list[dict[str, Any]] = []
        if boxes is not None and len(boxes) > 0:
            for i in range(len(boxes)):
                cls_id = int(boxes.cls[i].item())
                conf = float(boxes.conf[i].item())
                x1, y1, x2, y2 = [float(v) for v in boxes.xyxy[i].tolist()]
                w = max(1.0, x2 - x1)
                h = max(1.0, y2 - y1)
                label = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else str(cls_id)
                area_ratio = (w * h) / max(1.0, float(orig_w) * float(orig_h))
                defects.append({
                    "type": str(label),
                    "bbox": [round(x1, 1), round(y1, 1), round(w, 1), round(h, 1)],
                    "score": round(conf, 4),
                    "area_ratio": round(min(1.0, area_ratio), 6),
                })
        defects.sort(key=lambda d: (-float(d["score"]), d["bbox"][1], d["bbox"][0]))
        score = max((float(d["score"]) for d in defects), default=0.0)
        return {
            "score": round(score, 4),
            "verdict": "NG" if defects else "OK",
            "defects": defects,
            "width": int(orig_w),
            "height": int(orig_h),
            "anomaly_ratio": round(min(1.0, sum(float(d["area_ratio"]) for d in defects)), 6),
        }

    def _execute(
        self,
        model: VisionModel,
        image_path: Path,
        params: dict[str, Any],
        device: str = "cpu",
    ) -> dict[str, Any]:
        if model.framework in {"mobile_binary", "local_yolo"}:
            if model.framework == "local_yolo":
                from .spatial import load_classifier
            else:
                from .mobile import load_classifier
            key = (model.framework, model.sha256, device)
            with self._classifier_lock:
                if self._classifier is None or self._classifier[0] != key:
                    self._classifier = key, load_classifier(model.path, device)
                predict = self._classifier[1]
            return predict(image_path, params)
        if model.framework == "builtin":
            return _detect_builtin(image_path, params)
        if _is_ultralytics(model.framework):
            return self._run_ultralytics(model, image_path, params, device=device)
        raise VisionError(f"参数错误: 模型框架暂不支持本地执行: {model.framework}")

    def _binding(
        self,
        *,
        model_id: str,
        images: list[str],
        params: dict[str, Any] | None = None,
        project_id: str,
        user_id: str = "default",
        solution_id: str | None = None,
        solution_version: int | None = None,
        spec_hash: str | None = None,
        device: str = "cpu",
        seed: int | None = None,
    ) -> tuple[dict[str, Any], VisionModel]:
        self.projects.get(project_id, owner=user_id)
        try:
            model = project_model(self.registry, self.projects, project_id, user_id, model_id)
        except KeyError as exc:
            raise VisionError(f"参数错误: 视觉模型不存在: {model_id}") from exc
        if not model.available():
            raise VisionError(f"参数错误: 视觉模型不可用: {model_id}")
        normalized = normalize_params(params, model.framework)
        resolved_device = str(device or "cpu").strip()
        if resolved_device.lower() in ("", "auto"):
            if model.framework in {"mobile_binary", "local_yolo"} or _is_ultralytics(model.framework):
                try:
                    import torch  # type: ignore

                    resolved_device = "cuda:0" if torch.cuda.is_available() else "cpu"
                except Exception:  # noqa: BLE001
                    resolved_device = "cpu"
            else:
                resolved_device = "cpu"
        _, manifest = self._resolve_images(project_id, images, user_id)
        resolved_spec_hash = spec_hash or ""
        if solution_id is not None:
            from ..solution import SolutionStore

            solutions = SolutionStore(self.projects)
            solution = solutions.get(solution_id, user_id=user_id)
            if solution.project_id != project_id:
                raise VisionError("参数错误: 方案不属于当前项目")
            version_num = int(solution_version or solution.version)
            ver = solutions.get_version(solution_id, version_num, user_id=user_id)
            if params is None:
                normalized = normalize_params(ver.spec.get("params"), model.framework)
            resolved_spec_hash = ver.spec_hash
            solution_version = version_num
        if not resolved_spec_hash:
            resolved_spec_hash = stable_hash({"model_id": model_id, "params": normalized})
        meta = {
            "solution_id": solution_id,
            "solution_version": solution_version,
            "spec_hash": resolved_spec_hash,
            "model_id": model.id,
            "model_hash": model.model_hash(),
            "input_hash": stable_hash(manifest),
            "input_manifest": manifest,
            "params": normalized,
            "device": resolved_device,
            "seed": seed,
        }
        return meta, model

    def resolve_binding(
        self,
        *,
        model_id: str,
        images: list[str],
        params: dict[str, Any] | None = None,
        project_id: str,
        user_id: str = "default",
        solution_id: str | None = None,
        solution_version: int | None = None,
        spec_hash: str | None = None,
        device: str = "cpu",
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Resolve immutable run inputs without executing inference (background binding)."""
        meta, _ = self._binding(
            model_id=model_id, images=images, params=params, project_id=project_id,
            user_id=user_id, solution_id=solution_id, solution_version=solution_version,
            spec_hash=spec_hash, device=device, seed=seed,
        )
        return meta

    def verify_background_run(
        self,
        run_id: str,
        *,
        project_id: str,
        user_id: str = "default",
        expected: dict[str, Any],
    ) -> RunRecord:
        """Verify a completed background run against its submitted binding and evidence."""
        try:
            record = self.runs.get(run_id, user_id=user_id)
        except KeyError as exc:
            raise VisionError("执行记录不存在") from exc
        if record.project_id != project_id or record.owner != str(user_id):
            raise VisionError("执行记录归属不匹配")
        if record.status != "succeeded":
            raise VisionError(f"执行记录未成功: {record.status}")
        expected_binding = isinstance(expected, dict) and "input_hash" in expected
        for attr in ("model_id", "model_hash", "input_hash", "params", "spec_hash",
                     "solution_id", "solution_version", "device", "seed"):
            if expected_binding and attr in expected and getattr(record, attr) != expected.get(attr):
                raise VisionError(f"执行记录与提交绑定不一致: {attr}")
        if expected_binding and "input_manifest" in expected and record.input_manifest != expected.get("input_manifest"):
            raise VisionError("执行记录与提交样本不一致")
        if not record.input_manifest or record.input_hash != stable_hash(record.input_manifest):
            raise VisionError("执行输入清单校验失败")
        if len(record.results) != len(record.input_manifest):
            raise VisionError("执行结果与输入数量不一致")
        for src, result in zip(record.input_manifest, record.results):
            if (not isinstance(src, dict) or not isinstance(result, dict)
                    or src.get("file") != result.get("file") or src.get("sha256") != result.get("sha256")
                    or result.get("verdict") not in ("OK", "NG")):
                raise VisionError("执行结果与输入样本不一致")
        try:
            model = project_model(self.registry, self.projects, project_id, user_id, record.model_id)
            if not model.available() or model.model_hash() != record.model_hash:
                raise VisionError("执行记录模型与当前模型不一致")
        except (KeyError, ValueError, TypeError, OSError) as exc:
            raise VisionError("执行记录模型不可核验") from exc
        workspace = self.projects.workspace(project_id, owner=user_id)
        try:
            for src in record.input_manifest:
                path = resolve_within(workspace, src["file"])
                if file_sha256(path) != src["sha256"]:
                    raise VisionError(f"输入样本已变化: {src['file']}")
            for index in range(len(record.results)):
                self.sample_bytes(record, index, user_id)
        except (ValueError, OSError, KeyError) as exc:
            raise VisionError(str(exc) or "输入样本不可核验") from exc
        if record.solution_id is not None:
            from ..solution import SolutionStore

            try:
                solutions = SolutionStore(self.projects)
                solution = solutions.get(record.solution_id, user_id=user_id)
                if solution.project_id != project_id:
                    raise VisionError("执行记录方案归属不匹配")
                ver = solutions.get_version(record.solution_id, int(record.solution_version or 0), user_id=user_id)
                if ver.spec_hash != record.spec_hash:
                    raise VisionError("执行记录方案版本不一致")
            except (KeyError, ValueError, TypeError) as exc:
                raise VisionError("执行记录方案不可核验") from exc
        return record

    def run(
        self,
        *,
        model_id: str,
        images: list[str],
        params: dict[str, Any] | None = None,
        project_id: str,
        user_id: str = "default",
        solution_id: str | None = None,
        solution_version: int | None = None,
        spec_hash: str | None = None,
        device: str = "cpu",
        seed: int | None = None,
        cancel_event: threading.Event | None = None,
    ) -> str:
        meta, model = self._binding(
            model_id=model_id, images=images, params=params, project_id=project_id,
            user_id=user_id, solution_id=solution_id, solution_version=solution_version,
            spec_hash=spec_hash, device=device, seed=seed,
        )
        normalized = meta["params"]
        resolved_device = meta["device"]
        manifest = meta["input_manifest"]
        samples = SampleStore(self.projects, project_id, user_id)
        run_id = self.runs.create_pending(project_id, meta, user_id=user_id)
        self.runs.set_running(project_id, run_id, user_id=user_id)
        results: list[dict[str, Any]] = []
        try:
            for item in manifest:
                if cancel_event is not None and cancel_event.is_set():
                    self.runs.fail(project_id, run_id, "用户取消", status="cancelled", user_id=user_id)
                    return run_id
                image_path = samples.source(item)
                if file_sha256(image_path) != item["sha256"]:
                    raise VisionError("样本库内容校验失败")
                outcome = self._execute(model, image_path, normalized, device=resolved_device)
                if file_sha256(image_path) != item["sha256"]:
                    raise VisionError(f"推理期间样本发生变化: {item['file']}")
                outcome["verdict"] = _norm_verdict(outcome.get("verdict"))
                results.append({
                    "file": item["file"],
                    "sha256": item["sha256"],
                    "sample_id": item["sample_id"],
                    **outcome,
                })
            ng = sum(1 for item in results if item.get("verdict") == "NG")
            metrics = {
                "labeled": False,
                "total": len(results),
                "ng": ng,
                "ok": len(results) - ng,
                "ng_ratio": round(ng / len(results), 6) if results else 0.0,
            }
            self.runs.finish(project_id, run_id, results, metrics, user_id=user_id)
        except Exception as exc:  # noqa: BLE001
            if isinstance(exc, VisionError):
                message = str(exc)
            else:
                message = f"{type(exc).__name__}: {exc}"
            self.runs.fail(project_id, run_id, message, user_id=user_id)
            raise VisionError(f"执行失败: {message}") from exc
        return run_id

    def get_run(self, run_id: str, *, user_id: str = "default") -> RunRecord:
        return self.runs.get(run_id, user_id=user_id)

    def sample_bytes(self, record: RunRecord, index: int, user_id: str) -> bytes:
        if not 0 <= index < min(len(record.results), len(record.input_manifest)):
            raise VisionError("检测记录缺少输入信息")
        if stable_hash(record.input_manifest) != record.input_hash:
            raise VisionError("运行输入清单校验失败")
        source = record.input_manifest[index]
        if any(source.get(k) != record.results[index].get(k) for k in ("file", "sha256", "sample_id")):
            raise VisionError("检测结果与输入不一致")
        try:
            return SampleStore(self.projects, record.project_id, user_id).read(source)
        except ValueError as exc:
            raise VisionError(str(exc)) from exc
        except (KeyError, OSError) as exc:
            raise VisionError("原始样本不可用") from exc

    def inspect_sample(self, run_id: str, file: str, *, user_id: str = "default") -> dict[str, Any]:
        """Inspect one immutable input without re-running inference or exporting pixels."""
        from PIL import Image, ImageStat

        run = self.get_run(run_id, user_id=user_id)
        matches = [(i, item) for i, item in enumerate(run.results) if item["file"] == file]
        if len(matches) != 1:
            raise VisionError("运行记录中没有唯一匹配的样本")
        index, item = matches[0]
        data = self.sample_bytes(run, index, user_id)
        with Image.open(BytesIO(data)) as image:
            width, height = image.size
            if (width, height) != (item.get("width"), item.get("height")):
                raise VisionError("检测记录与样本尺寸不一致")
            orientation = image.getexif().get(274, 1)
            gray = image.convert("RGB").convert("L")
            stats = ImageStat.Stat(gray)
        defects = item.get("defects") or []
        regions = sorted(defects, key=lambda box: box["score"], reverse=True)[:20]
        return dict(run_id=run_id, file=file, index=index, sha256=item["sha256"],
                    width=width, height=height, orientation=orientation,
                    gray_mean=round(stats.mean[0], 2), gray_range=list(gray.getextrema()),
                    image_quality=image_quality(gray),
                    verdict=item["verdict"], score=item["score"], params=run.params,
                    region_count=len(defects), regions=[
                        {key: box[key] for key in ("type", "bbox", "score")} for box in regions
                    ])

    def overlay(self, run_id: str, *, user_id: str = "default") -> list[str]:
        record = self.runs.get(run_id, user_id=user_id)
        out_dir = self.projects.base_dir / "projects" / safe_segment(record.project_id, "project_id") / "runs" / "overlays" / safe_segment(run_id, "run_id")
        out_dir.mkdir(parents=True, exist_ok=True)
        paths: list[str] = []
        for index, result in enumerate(record.results):
            rel = result.get("file")
            image = self.sample_bytes(record, index, user_id)
            target = out_dir / overlay_filename(index, Path(str(rel)).name)
            draw_overlay(BytesIO(image), result, target)
            paths.append(str(target))
        atomic_write_json(out_dir / "index.json", {"run_id": run_id, "overlays": paths})
        return paths

    def metrics(
        self,
        run_id: str,
        *,
        truth_path: str | None = None,
        user_id: str = "default",
    ) -> dict[str, Any]:
        record = self.runs.get(run_id, user_id=user_id)
        total = len(record.results)
        ng = sum(1 for item in record.results if _norm_verdict(item.get("verdict")) == "NG")
        base = {
            "run_id": run_id,
            "labeled": False,
            "total": total,
            "ng": ng,
            "ok": total - ng,
            "ng_ratio": round(ng / total, 6) if total else 0.0,
        }
        if truth_path is None:
            return base
        workspace = self.projects.workspace(record.project_id, owner=user_id)
        try:
            path = resolve_within(workspace, truth_path)
        except ValueError as exc:
            raise VisionError(f"安全拒绝: 真值路径越出工作区: {truth_path}") from exc
        if not path.is_file():
            raise VisionError(f"参数错误: 真值文件不存在: {truth_path}")
        import json

        labels: dict[str, str] = {}

        def unique(pairs):
            obj = {}
            for key, value in pairs:
                if key in obj:
                    raise VisionError(f"重复的真值字段: {key}")
                obj[key] = value
            return obj

        try:
            raw = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)
            if isinstance(raw, dict) and isinstance(raw.get("labels"), dict):
                raw = raw["labels"]
            if isinstance(raw, dict):
                raw = [{"file": key, "verdict": value} for key, value in raw.items()]
            if not isinstance(raw, list):
                raise VisionError("真值文件应为字典或数组")
            for row in raw:
                name = row.get("file") if isinstance(row, dict) else None
                if not isinstance(name, str) or not name.strip() or sample_path(name) in labels:
                    raise VisionError("无效或重复的真值路径")
                labels[sample_path(name)] = _norm_verdict(row.get("verdict"))
            metrics = evaluate(self.projects, record, labels, "truth", user_id, truth_path=truth_path)
        except (ValueError, OSError) as exc:
            raise VisionError(str(exc)) from exc
        return {**base, **metrics, "truth_path": truth_path}


def _norm_verdict(value: Any) -> str:
    try:
        return norm_verdict(value)
    except ValueError as exc:
        raise VisionError(str(exc)) from exc

"""部署适配与验收：目标环境画像、部署包（模型权重+配置+自检脚本）、目标机验证与验收记录。"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any

from .export_scripts import ULTRALYTICS_STANDALONE_SCRIPT
from .project import ProjectStore
from .quality import deployment_evidence, quality_gate
from .runs import RunStore
from .solution import SolutionStore
from .standalone import STANDALONE_SCRIPT
from .util import atomic_write_json, atomic_write_text, file_sha256, now_iso, read_json, safe_segment
from .vision.runner import ULTRALYTICS_FRAMEWORKS, matches_evidence, normalize_params, verified_run

_VERIFY_SCRIPT = '''#!/usr/bin/env python
"""部署包目标机自检脚本：检查依赖、模型哈希，并运行检测脚本核对结果。

用法：python verify_install.py --workspace <项目工作区> --output verify_result.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", default=".")
    parser.add_argument("--output", default=str(Path(__file__).with_name("verify_result.json")))
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    cfg = json.loads((here / "config" / "config.json").read_text(encoding="utf-8"))
    manifest = json.loads((here / "manifest.json").read_text(encoding="utf-8"))
    checks = []

    def add(name: str, ok: bool, detail: str = "") -> None:
        checks.append({"name": name, "status": "pass" if ok else "fail", "detail": detail})

    add("python_version", sys.version_info >= (3, 10), sys.version.split()[0])
    model = cfg.get("model") or {}
    framework = str(model.get("framework") or (manifest.get("model") or {}).get("framework") or "").lower()
    try:
        import PIL  # noqa: F401
        import numpy  # noqa: F401
        add("dependencies", True, f"Pillow={PIL.__version__} numpy={numpy.__version__}")
    except Exception as exc:  # noqa: BLE001
        add("dependencies", False, f"{type(exc).__name__}: {exc}")
    if framework in ("ultralytics", "yolo", "yolov8", "yolov11", "yolov12"):
        try:
            import torch  # noqa: F401
            import torchvision  # noqa: F401
            import ultralytics  # noqa: F401
            add("yolo_dependencies", True,
                f"torch={torch.__version__} torchvision={torchvision.__version__} ultralytics={ultralytics.__version__}")
        except Exception as exc:  # noqa: BLE001
            add("yolo_dependencies", False, f"{type(exc).__name__}: {exc}")
    weights = manifest.get("weights") or []
    if weights:
        ok = True
        detail = []
        for item in weights:
            path = here / item["file"]
            if not path.is_file():
                ok = False
                detail.append(f"missing {item['file']}")
                continue
            digest = sha256(path)
            if digest != item.get("sha256"):
                ok = False
                detail.append(f"hash mismatch {item['file']}")
            else:
                detail.append(f"{item['file']} ok")
        add("model_weights", ok, "; ".join(detail))
    else:
        add("model_weights", True, f"{model.get('id')} (内置模型，无外部权重)")

    runner = here / "run_inspect.py"
    add("runner_present", runner.is_file(), str(runner))
    result_path = here / "verify_scan.json"
    proc = subprocess.run(
        [sys.executable, str(runner), "--config", str(here / "config" / "config.json"),
         "--workspace", args.workspace, "--output", str(result_path)],
        cwd=str(here), capture_output=True, text=True, timeout=120,
    )
    add("runner_exit", proc.returncode == 0, (proc.stderr or proc.stdout or "")[-300:])
    results = []
    if result_path.is_file():
        try:
            results = json.loads(result_path.read_text(encoding="utf-8")).get("results", [])
        except Exception:  # noqa: BLE001
            results = []
    add("runner_results", bool(results), f"{len(results)} frames")
    ok = all(c["status"] == "pass" for c in checks)
    payload = {
        "ok": ok,
        "checked_at": __import__("time").strftime("%Y-%m-%dT%H:%M:%S"),
        "model": model,
        "workspace": str(Path(args.workspace).resolve()),
        "checks": checks,
        "results": [{"file": r.get("file"), "sha256": r.get("sha256"), "verdict": r.get("verdict"), "score": r.get("score")} for r in results],
    }
    Path(args.output).write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"ok": ok, "checks": len(checks), "frames": len(results)}, ensure_ascii=False))
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
'''


class DeploymentError(ValueError):
    pass


class DeploymentService:
    def __init__(
        self,
        projects: ProjectStore,
        runs: RunStore,
        solutions: SolutionStore,
        registry,
        *,
        data_dir: str | Path,
    ):
        self.projects = projects
        self.runs = runs
        self.solutions = solutions
        self.registry = registry
        self.data_dir = Path(data_dir).resolve()

    # ---------- 目录与查询 ----------

    def _root(self, project_id: str, user_id: str | None = None) -> Path:
        self.projects.get(project_id, owner=user_id)
        path = self.data_dir / "projects" / safe_segment(project_id, "project_id") / "deployments"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _record_path(self, project_id: str, deploy_id: str) -> Path:
        return self._root(project_id) / safe_segment(deploy_id, "deploy_id") / "deployment.json"

    def list(self, project_id: str, *, user_id: str = "default", limit: int = 20) -> list[dict[str, Any]]:
        root = self._root(project_id, user_id)
        items: list[dict[str, Any]] = []
        for folder in sorted(root.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if not folder.is_dir():
                continue
            data = read_json(folder / "deployment.json")
            if isinstance(data, dict) and data.get("owner") == str(user_id):
                items.append(data)
            if len(items) >= max(1, int(limit)):
                break
        return items

    def get(self, deploy_id: str, *, user_id: str = "default") -> dict[str, Any]:
        needle = safe_segment(deploy_id, "deploy_id")
        for project in self.projects.list(owner=user_id):
            data = read_json(self._root(project.id) / needle / "deployment.json")
            if isinstance(data, dict) and data.get("owner") == str(user_id):
                return data
        raise KeyError(f"部署包不存在: {deploy_id}")

    # ---------- 环境画像与检查 ----------

    @staticmethod
    def probe_environment() -> dict[str, Any]:
        env: dict[str, Any] = {
            "platform": platform.platform(),
            "system": platform.system(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "python_executable": sys.executable,
            "cpu_count": os.cpu_count(),
            "cuda": "not_detected",
        }
        versions: dict[str, Any] = {}
        for module, dist in (("PIL", "Pillow"), ("numpy", "numpy"), ("cv2", "opencv-python")):
            try:
                spec = importlib.util.find_spec(module)
            except Exception:  # noqa: BLE001
                spec = None
            if spec is None:
                versions[dist] = None
                continue
            try:
                mod = __import__(module)
                versions[dist] = getattr(mod, "__version__", "unknown")
            except Exception:  # noqa: BLE001
                versions[dist] = "unknown"
        env["packages"] = versions
        nvidia = shutil.which("nvidia-smi")
        if nvidia:
            try:
                proc = subprocess.run(
                    [nvidia, "--query-gpu=name,memory.total", "--format=csv,noheader"],
                    capture_output=True, text=True, timeout=5,
                )
                if proc.returncode == 0 and proc.stdout.strip():
                    env["cuda"] = "detected"
                    env["gpus"] = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
            except Exception:  # noqa: BLE001
                pass
        return env

    def _target_env(self, project, args_target: dict[str, Any] | None) -> dict[str, Any]:
        if isinstance(args_target, dict):
            return dict(args_target)
        spec_target = project.spec.get("target_env") if isinstance(project.spec, dict) else None
        if isinstance(spec_target, dict):
            return dict(spec_target)
        return {}

    def check(
        self,
        project_id: str,
        *,
        solution_id: str | None = None,
        target_env: dict[str, Any] | None = None,
        user_id: str = "default",
    ) -> dict[str, Any]:
        project = self.projects.get(project_id, owner=user_id)
        env = self.probe_environment()
        target = self._target_env(project, target_env)
        checks: list[dict[str, Any]] = []

        def add(name: str, status: str, detail: str) -> None:
            checks.append({"name": name, "status": status, "detail": detail})

        target_cuda = target.get("cuda") if isinstance(target, dict) else None
        if target_cuda is True or str(target_cuda).lower() in ("true", "1", "yes", "required"):
            add(
                "cuda",
                "pass" if env.get("cuda") == "detected" else "fail",
                f"目标机要求 CUDA；当前环境：{env.get('cuda')}",
            )
        elif target_cuda is False or str(target_cuda).lower() in ("false", "0", "none", "cpu"):
            add("cuda", "pass", "目标机为 CPU 环境（无需 CUDA）")
        else:
            add("cuda", "warn", "未声明目标机是否需要 CUDA（请补充 target_env.cuda）")
        pkg = env.get("packages") or {}
        add(
            "dependencies",
            "pass" if pkg.get("Pillow") and pkg.get("numpy") else "fail",
            f"Pillow={pkg.get('Pillow')} numpy={pkg.get('numpy')}",
        )
        if target.get("python"):
            want = str(target.get("python"))
            add("python", "pass" if env.get("python", "").startswith(want.split(".")[0]) else "warn",
                f"目标 {want} / 当前 {env.get('python')}")
        else:
            add("python", "warn", "未声明目标机 Python 版本（可选）")

        solution = None
        if solution_id:
            try:
                solution = self.solutions.get(solution_id, user_id=user_id)
                if solution.project_id != project_id:
                    add("solution", "fail", "方案不属于当前项目")
                    solution = None
                else:
                    add("solution", "pass", f"{solution.name} v{solution.version} [{solution.status}]")
            except KeyError:
                add("solution", "fail", f"方案不存在: {solution_id}")
        else:
            items = self.solutions.list(project_id, user_id=user_id)
            solution = items[0] if items else None
            add("solution", "pass" if solution else "warn", solution.name if solution else "项目暂无方案")

        ver = None
        spec: dict[str, Any] = {}
        if solution is not None and solution.version > 0:
            try:
                ver = self.solutions.get_version(solution.id, solution.version, user_id=user_id)
                spec = ver.spec
            except KeyError:
                spec = {}
        model_cfg = spec.get("model") if isinstance(spec.get("model"), dict) else {}
        model_id = str(model_cfg.get("id") or "")
        if model_id:
            try:
                model = self.registry.get(model_id)
                add("model", "pass" if model.available() else "fail",
                    f"{model.id} framework={model.framework} hash={model.model_hash()[:12]}…")
                if model.framework != "builtin":
                    add("model_weights", "pass" if model.path and Path(model.path).is_file() else "fail",
                        model.path or "未配置权重路径")
                else:
                    add("model_weights", "pass", "内置确定性模型（无需外部权重）")
            except KeyError:
                add("model", "fail", f"视觉模型不存在: {model_id}")
        else:
            add("model", "warn", "方案未指定模型 id")

        latest = gate = None
        if ver is not None and model_id:
            latest, gate = deployment_evidence(self, project_id, ver, user_id)
        elif ver is not None:
            gate = quality_gate(self, project_id, ver, None, user_id)
        if solution is not None:
            if latest is None:
                add("solution_verified", "warn", "没有匹配当前版本、模型与参数的成功执行记录（未验证）")
            else:
                add("solution_verified", "pass" if latest.status == "succeeded" else "warn",
                    f"最新 RunRecord {latest.id} status={latest.status}")
        if gate is not None:
            add("quality_gate", gate["status"], gate["detail"])
        ok = all(c["status"] != "fail" for c in checks)
        return {
            "ok": ok,
            "environment": env,
            "target_env": target,
            "solution": solution.to_dict() if solution else None,
            "checks": checks,
            "quality_gate": gate,
        }

    # ---------- 打包 ----------

    def package(
        self,
        project_id: str,
        *,
        solution_id: str | None = None,
        target_env: dict[str, Any] | None = None,
        include_weights: bool = True,
        images: list[str] | None = None,
        user_id: str = "default",
    ) -> dict[str, Any]:
        project = self.projects.get(project_id, owner=user_id)
        solutions = self.solutions.list(project_id, user_id=user_id)
        solution = None
        if solution_id:
            solution = self.solutions.get(solution_id, user_id=user_id)
            if solution.project_id != project_id:
                raise DeploymentError("方案不属于当前项目")
        elif solutions:
            solution = solutions[0]
        if solution is None or solution.version <= 0:
            raise DeploymentError("没有可部署的方案版本，请先创建并试跑方案")
        ver = self.solutions.get_version(solution.id, solution.version, user_id=user_id)
        spec = ver.spec
        model_cfg = spec.get("model") if isinstance(spec.get("model"), dict) else {}
        model_id = str(model_cfg.get("id") or "")
        if not model_id:
            raise DeploymentError("方案 spec 缺少 model.id")
        try:
            model = self.registry.get(model_id)
        except KeyError as exc:
            raise DeploymentError(f"视觉模型不存在: {model_id}") from exc
        if not model.available():
            raise DeploymentError(f"视觉模型不可用: {model_id}")
        is_ultra = model.framework in ULTRALYTICS_FRAMEWORKS
        if model.framework != "builtin" and not is_ultra:
            raise DeploymentError(f"当前部署脚本仅支持 builtin / ultralytics 模型框架，{model.framework} 暂未支持")
        raw_params = spec.get("params") if isinstance(spec.get("params"), dict) else {}
        params = normalize_params(raw_params, model.framework)
        latest_run, gate = deployment_evidence(self, project_id, ver, user_id, images=images or None, persist=True)
        if gate["status"] == "fail":
            raise DeploymentError(gate["detail"])
        config_images = list(images or [])
        if not config_images and latest_run is not None:
            config_images = [item["file"] for item in latest_run.input_manifest]
        target = self._target_env(project, target_env)

        deploy_id = f"dep_{uuid.uuid4().hex[:12]}"
        out_dir = self._root(project_id, user_id) / deploy_id
        (out_dir / "config").mkdir(parents=True, exist_ok=True)
        (out_dir / "model").mkdir(parents=True, exist_ok=True)

        weights: list[dict[str, Any]] = []
        model_meta: dict[str, Any] = {
            "id": model.id,
            "name": model.name,
            "framework": model.framework,
            "version": model.version,
            "model_hash": model.model_hash(),
        }
        if model.framework == "builtin":
            atomic_write_json(out_dir / "model" / "model.json", {
                "id": model.id, "name": model.name, "framework": model.framework,
                "version": model.version, "model_hash": model.model_hash(),
            })
        else:
            if not model.path or not Path(model.path).is_file():
                raise DeploymentError(f"模型权重文件不存在: {model.path}")
            if not include_weights:
                raise DeploymentError("外部模型必须随包携带权重（include_weights=true）")
            src = Path(model.path)
            dst = out_dir / "model" / src.name
            shutil.copy2(src, dst)
            digest = file_sha256(dst)
            model_meta["weights_path"] = f"model/{src.name}"
            weights.append({"file": f"model/{src.name}", "sha256": digest, "source": str(src)})
            if digest != model_meta["model_hash"] or (latest_run and latest_run.model_hash != digest):
                raise DeploymentError("模型权重哈希校验失败")

        cfg = {
            "deployment_id": deploy_id,
            "project_id": project_id,
            "solution_id": solution.id,
            "solution_name": solution.name,
            "version": solution.version,
            "spec": spec,
            "spec_hash": ver.spec_hash,
            "model": model_meta,
            "params": params,
            "images": config_images,
            "device": latest_run.device if latest_run is not None else "cpu",
            "target_env": target,
            "created_at": now_iso(),
        }
        atomic_write_json(out_dir / "config" / "config.json", cfg)
        req_lines = ["Pillow>=9.0", "numpy>=1.21"]
        if is_ultra:
            req_lines = ["torch>=2.2", "torchvision>=0.17", "ultralytics>=8.2", "Pillow>=9.0", "numpy>=1.21"]
        elif model.framework == "torch":
            req_lines.append("torch>=2.0")
        atomic_write_text(out_dir / "requirements.txt", "\n".join(req_lines) + "\n")
        atomic_write_text(out_dir / "run_inspect.py", ULTRALYTICS_STANDALONE_SCRIPT if is_ultra else STANDALONE_SCRIPT)
        atomic_write_text(out_dir / "verify_install.py", _VERIFY_SCRIPT)

        manifest = {
            "deployment_id": deploy_id,
            "solution_id": solution.id,
            "solution_name": solution.name,
            "version": solution.version,
            "spec_hash": ver.spec_hash,
            "model": cfg["model"],
            "weights": weights,
            "target_env": target,
            "source_run_id": latest_run.id if latest_run else None,
            "source_input_hash": latest_run.input_hash if latest_run else None,
            "verified_by_run": bool(latest_run and latest_run.status == "succeeded"),
            "quality_gate": gate,
            "files": [],
            "created_at": now_iso(),
        }
        atomic_write_json(out_dir / "manifest.json", manifest)
        # 计算文件哈希（不含 manifest 自身）
        file_entries: list[dict[str, Any]] = []
        for path in sorted(out_dir.rglob("*")):
            if not path.is_file() or path.name in ("manifest.json", "deployment.json"):
                continue
            rel = path.relative_to(out_dir).as_posix()
            file_entries.append({"file": rel, "size": path.stat().st_size, "sha256": file_sha256(path)})
        manifest["files"] = file_entries
        atomic_write_json(out_dir / "manifest.json", manifest)

        zip_path = out_dir / f"{deploy_id}.zip"
        import zipfile

        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for path in sorted(out_dir.rglob("*")):
                if not path.is_file() or path == zip_path:
                    continue
                zf.write(path, path.relative_to(out_dir).as_posix())
        record = {
            "deployment_id": deploy_id,
            "project_id": project_id,
            "owner": user_id,
            "solution_id": solution.id,
            "solution_name": solution.name,
            "solution_version": solution.version,
            "spec_hash": ver.spec_hash,
            "model": cfg["model"],
            "target_env": target,
            "package_dir": str(out_dir),
            "zip_path": str(zip_path),
            "zip_sha256": file_sha256(zip_path),
            "quality_gate": gate,
            "status": "packaged",
            "verification": None,
            "acceptance": None,
            "created_at": now_iso(),
        }
        self._save_record(record)
        self.projects.trace(project_id, "deployment.package", deploy_id, {"solution_id": solution.id, "version": solution.version}, owner=user_id)
        return record

    def _save_record(self, record: dict[str, Any]) -> None:
        out_dir = self._root(record["project_id"], record["owner"]) / safe_segment(record["deployment_id"], "deploy_id")
        out_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(out_dir / "deployment.json", record)

    # ---------- 目标机验证 ----------

    def verify(self, deploy_id: str, *, user_id: str = "default", workspace: str | None = None) -> dict[str, Any]:
        record = self.get(deploy_id, user_id=user_id)
        out_dir = Path(record["package_dir"])
        verify_script = out_dir / "verify_install.py"
        output = out_dir / "verify_result.json"
        try:
            if not verify_script.is_file():
                raise DeploymentError("部署包缺少 verify_install.py")
            ws = Path(workspace).resolve() if workspace else self.projects.workspace(record["project_id"], owner=user_id)
            proc = subprocess.run(
                [sys.executable, str(verify_script), "--workspace", str(ws), "--output", str(output)],
                cwd=str(out_dir), capture_output=True, text=True, timeout=180,
            )
            result = read_json(output)
            if not isinstance(result, dict):
                result = {
                    "ok": False,
                    "checks": [{"name": "verify_script", "status": "fail", "detail": (proc.stderr or proc.stdout or "")[-500:]}],
                }
            verification = {
                "ok": bool(result.get("ok")) and proc.returncode == 0,
                "returncode": proc.returncode,
                "checked_at": now_iso(),
                "checks": result.get("checks") or [],
                "results": result.get("results") or [],
                "stdout": (proc.stdout or "")[-500:],
                "stderr": (proc.stderr or "")[-500:],
            }
        except Exception as exc:  # noqa: BLE001
            verification = {
                "ok": False,
                "returncode": -1,
                "checked_at": now_iso(),
                "checks": [{"name": "verify_script", "status": "fail", "detail": f"{type(exc).__name__}: {exc}"}],
                "results": [],
            }
        verification["id"] = uuid.uuid4().hex
        if record.get("acceptance"):
            record.setdefault("acceptance_history", []).append({
                "acceptance": record["acceptance"], "verification": record.get("verification"),
            })
        record["acceptance"] = None
        record["verification"] = verification
        record["status"] = "verified" if verification["ok"] else "verification_failed"
        self._save_record(record)
        self.projects.trace(
            record["project_id"], "deployment.verify", deploy_id,
            {"ok": verification["ok"]}, owner=user_id,
        )
        return record

    # ---------- 交付验收 ----------

    def accept(
        self,
        deploy_id: str,
        *,
        expected_display: str,
        verifier: str = "",
        user_id: str = "default",
        auto_verify: bool = True,
        workspace: str | None = None,
    ) -> dict[str, Any]:
        record = self.get(deploy_id, user_id=user_id)
        if auto_verify and not (record.get("verification") or {}).get("ok"):
            record = self.verify(deploy_id, user_id=user_id, workspace=workspace)
        out_dir = Path(record["package_dir"])
        manifest = read_json(out_dir / "manifest.json") or {}
        checks: list[dict[str, Any]] = []

        def add(name: str, ok: bool, detail: str) -> None:
            checks.append({"name": name, "status": "pass" if ok else "fail", "detail": detail})

        integrity_ok = True
        integrity_detail = []
        for item in manifest.get("files") or []:
            path = out_dir / str(item.get("file"))
            if not path.is_file() or file_sha256(path) != item.get("sha256"):
                integrity_ok = False
                integrity_detail.append(f"坏文件 {item.get('file')}")
        add("package_integrity", integrity_ok, "; ".join(integrity_detail) or "所有文件哈希一致")

        weights_ok = True
        weight_detail = []
        for item in manifest.get("weights") or []:
            path = out_dir / str(item.get("file"))
            if not path.is_file() or file_sha256(path) != item.get("sha256"):
                weights_ok = False
                weight_detail.append(f"权重缺失/哈希不符 {item.get('file')}")
            else:
                weight_detail.append(f"{item.get('file')} 校验通过")
        add("model_weights", weights_ok, "; ".join(weight_detail) or "内置模型（无外部权重）")

        verification = record.get("verification") or {}
        add("verification", bool(verification.get("ok")), f"returncode={verification.get('returncode')}")
        add("expected_display", bool(str(expected_display or "").strip()), str(expected_display or "未填写预期显示"))
        source_id = manifest.get("source_run_id")
        source_ok = False
        if source_id and manifest.get("verified_by_run") is True:
            try:
                cfg = read_json(out_dir / "config" / "config.json")
                ver = self.solutions.get_version(record["solution_id"], record["solution_version"], user_id=user_id)
                run = self.runs.get(source_id, user_id=user_id)
                model = record["model"]
                def signatures(rows):
                    return sorted((row["file"], row["sha256"], row["verdict"]) for row in rows)

                source_ok = (
                    cfg["model"] == model == manifest["model"]
                    and cfg["params"] == normalize_params(ver.spec.get("params"), model["framework"])
                    and model["id"] == ver.spec["model"]["id"]
                    and cfg["spec_hash"] == ver.spec_hash == manifest["spec_hash"]
                    and manifest["version"] == ver.version and manifest["solution_id"] == ver.solution_id
                    and run.input_hash == manifest["source_input_hash"]
                    and signatures(run.results) == signatures(verification.get("results") or [])
                    and matches_evidence(run, record["project_id"], ver, model["id"], model["model_hash"], cfg["params"])
                )
            except (KeyError, ValueError, TypeError, OSError):
                source_ok = False
        add("solution_verified_by_run", source_ok, f"source_run={source_id}")

        if source_ok:
            saved = record.get("quality_gate")
            live = verified_run(self.runs, self.registry, record["project_id"], ver, user_id, run_id=source_id)
            gate = quality_gate(self, record["project_id"], ver, live, user_id, acceptance=saved)
            unchanged = saved == manifest.get("quality_gate") and (
                saved == gate or (saved is None and gate["status"] == "warn")
            )
            if not unchanged or gate["status"] == "fail":
                add("quality_gate", False, gate["detail"] if gate["status"] == "fail"
                    else "回归集或版本评估证据已变化，请重新打包")
            elif gate["status"] == "pass":
                add("quality_gate", True, gate["detail"])
            else:
                checks.append({"name": "quality_gate", "status": "warn", "detail": gate["detail"]})

        passed = all(check["status"] != "fail" for check in checks)
        acceptance = {
            "verification_id": verification.get("id"),
            "status": "passed" if passed else "failed",
            "expected_display": str(expected_display or ""),
            "verifier": str(verifier or user_id),
            "checks": checks,
            "verified_at": now_iso(),
            "source_run_id": manifest.get("source_run_id"),
        }
        record["acceptance"] = acceptance
        record["status"] = "accepted" if passed else "acceptance_failed"
        self._save_record(record)
        self.projects.trace(
            record["project_id"], "deployment.accept", deploy_id,
            {"status": acceptance["status"], "verifier": acceptance["verifier"]}, owner=user_id,
        )
        return record

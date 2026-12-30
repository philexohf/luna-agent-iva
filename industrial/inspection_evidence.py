"""Evidence pinned to one defect-inspection chain, never selected by recency."""

import json

from .quality import quality_gate
from .vision.runner import verified_run


CHAIN_EVIDENCE_TOOLS = frozenset({"project_update", "solution_create", "solution_apply", "vision_run"})


class InspectionEvidence:
    def __init__(self, agent):
        self.agent = agent
        self.pid = agent.current_project_id
        self.uid = agent.user_id
        self.sid = None
        self.version = None
        self.trial = None
        self.final = None

    def verdict(self):
        if not self.final:
            return "系统核验：尚未验证定稿版本，请核对试跑和复测证据。"
        gate = self.final["gate"]
        label = {"pass": "回归门禁通过", "fail": "回归门禁未通过", "warn": "仅完成复测，未做回归验收"}
        return (f"系统核验：v{self.version} · {self.final['run_id']} · "
                f"{label[gate['status']]}。{gate['detail']}")

    def guard(self, name, args):
        if not self.pid or self.agent.current_project_id != self.pid or (
                args.get("project_id") or self.pid) != self.pid:
            raise ValueError("检测流程必须使用启动时的项目")
        if name == "project_update":
            return
        if name == "solution_create":
            if self.sid:
                raise ValueError("本流程已经创建方案")
            return
        if not self.sid or args.get("solution_id") != self.sid:
            raise ValueError("必须指定本流程创建的方案")
        if name == "vision_run":
            if self.final or (self.trial and self.version == self.trial["version"]):
                raise ValueError("本环节已有检测回执")
            if args.get("background") or args.get("solution_version") not in (None, self.version):
                raise ValueError("必须同步运行当前方案版本")
            return
        if not self.trial or self.version != self.trial["version"]:
            raise ValueError("缺少本版本试跑证据")
        if {"truth_path", "quality_gate"} & args["patch"].keys():
            raise ValueError("定稿不能修改真值来源或验收门禁")
        # Approval can take time. Recheck after approval and use CAS for the write.
        if self._verify(self.trial["run_id"], None) != self.trial:
            raise ValueError("试跑证据已变化，请重新试跑")
        return self.version

    def _current(self):
        store = self.agent.solutions
        sol = store.get(self.sid, user_id=self.uid)
        if sol.project_id != self.pid or sol.version != self.version:
            raise ValueError("方案版本已变化")
        return store.get_version(self.sid, self.version, user_id=self.uid)

    def _verify(self, run_id, images, *, assess=False):
        if not isinstance(run_id, str) or not run_id:
            raise ValueError("缺少运行编号")
        ver = self._current()
        a = self.agent
        run = verified_run(a.runs, a.vision_registry, self.pid, ver, self.uid,
                           images=images, run_id=run_id)
        if not run:
            raise ValueError("无法核实运行记录")
        evidence = dict(solution_id=self.sid, version=self.version, spec_hash=ver.spec_hash,
                        run_id=run.id, input_hash=run.input_hash, samples=len(run.results))
        truth = ver.spec.get("truth_path")
        if truth:
            if not isinstance(truth, str):
                raise ValueError("真值路径无效")
            metrics = a.vision.metrics(run.id, truth_path=truth, user_id=self.uid)
            if metrics["matched"] != len(run.results):
                raise ValueError("真值未覆盖全部样本")
            evidence.update({k: metrics[k] for k in ("evaluation_id", "truth_hash", "fp", "fn")})
        if self.trial and any(evidence.get(k) != self.trial.get(k) for k in ("input_hash", "truth_hash")):
            raise ValueError("样本或真值发生变化")
        if self.trial and self.version != self.trial["version"]:
            evidence["trial"] = self.trial
        if assess or "trial" in evidence:
            evidence["gate"] = quality_gate(a.deployment, self.pid, ver, run, self.uid, persist=True)
        return evidence

    def resolve(self, name, args, result, *, standalone=False):
        if name not in CHAIN_EVIDENCE_TOOLS:
            return "success", result
        data = None
        try:
            data = json.loads(result)
            if not isinstance(data, dict) or data.get("ok") is not True:
                return "unverified", result
            if name == "solution_create":
                self.sid = data["solution"]["id"]
                self.version = data["solution"]["version"]
                self._current()
            elif name == "solution_apply":
                self.version += 1
                if data["version"] != self._current().to_dict():
                    raise ValueError("版本回执不匹配")
            elif name == "vision_run":
                if data.get("status") != "succeeded" or not args.get("images"):
                    return "unverified", result
                if standalone:
                    self.sid = args["solution_id"]
                    solution = self.agent.solutions.get(self.sid, user_id=self.uid)
                    self.version = args.get("solution_version") or solution.version
                evidence = self._verify(data["run_id"], args["images"], assess=standalone)
                if not standalone and not self.trial:
                    self.trial = evidence
                if "gate" in evidence:
                    self.final = evidence
                data["evidence"] = evidence
                result = json.dumps(data, ensure_ascii=False)
                if evidence.get("gate", {}).get("status") == "fail":
                    return "unverified", result
        except (ValueError, KeyError, TypeError, OSError, AttributeError):
            return "unverified", json.dumps({"ok": False, "error": "证据校验失败，请核对版本、样本与真值",
                                             "receipt": data}, ensure_ascii=False)
        return "success", result

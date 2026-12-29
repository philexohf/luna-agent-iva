"""Run with python -m benchmarks from the repository root."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from _bootstrap import ensure_package_importable

ensure_package_importable()

from luna_industrial.engine.jobs import JobManager
from luna_industrial.industrial import joint_review
from luna_industrial.industrial.evaluation import build_snapshot
from luna_industrial.industrial.experiments import Experiments
from luna_industrial.industrial.project import ProjectStore
from luna_industrial.industrial.runs import RunStore
from luna_industrial.industrial.solution import SolutionStore
from luna_industrial.industrial.vision.models import VisionModelRegistry
from luna_industrial.industrial.vision.batch import batch_report
from luna_industrial.industrial.vision.runner import VisionRunner

from .samples import CASES, prepare

MODEL = "builtin-anomaly-v1"
SPEC = {"model": {"id": MODEL}, "quality_gate": {}}


def complete(jobs, job):
    result = jobs.wait(job.id, timeout=600)
    if result.status != "succeeded":
        raise RuntimeError(result.error or result.status)
    return result.result


def replay(service, jobs, pid, sid, after):
    """Check same-set replay only. This does not measure transfer to a new batch."""
    preview = after.get("experience_preview")
    if not preview or not preview["passed"] or preview["outcome"] != "improved" or preview["introduced"]:
        return None
    saved = service.save_experience(sid, preview["id"])
    target = service.solutions.create(pid, "replay", SPEC)
    review = service.review(target.id)
    result = complete(jobs, service.submit(jobs, target.id, experience_id=saved["id"],
                                           expected_context=review["context_id"]))
    rows = service.get(target.id, result["experiment_id"])["rows"]
    selected = next((r for r in rows if r["index"] == result["recommended"]), None)
    replayed = service.review(target.id)["experiences"][0]["replays"]
    return dict(same_set=True, candidate_count=len(rows) - 1, verified_outcome=replayed["current"],
                reproduced=bool(selected and selected["changes"] == saved["changes"]
                                and all(selected[k] == saved["after"][k] for k in ("fp", "fn"))))


def evaluate(service, jobs, pid, sid, splits, adaptive_budget):
    tune, test = splits["tune"], splits["test"]
    for file, label in tune.items():
        service.feedback.add_regression(pid, sample=file, expected_verdict=label)

    def retest():
        service.vision.run(project_id=pid, solution_id=sid, images=sorted(tune), model_id=MODEL)
        review = service.review(sid)
        if not review.get("evidence_id"):
            raise RuntimeError("无法取得完整调参集证据")
        return review

    def independent(params):
        rid = service.vision.run(project_id=pid, images=sorted(test), model_id=MODEL, params=params)
        run = service.vision.get_run(rid)
        metrics = build_snapshot(run, test, "benchmark")["metrics"]
        if metrics["matched"] != len(test):
            raise RuntimeError("独立测试集未完整计分")
        return rid, {k: metrics[k] for k in ("tp", "tn", "fp", "fn", "accuracy", "precision", "recall",
                                        "false_positive_rate", "false_negative_rate")}

    before = retest()
    joint = complete(jobs, joint_review.submit(service, jobs, sid, before["evidence_id"]))
    patches = before.get("diagnosis", {}).get("patches", [])
    changes, trials, after, adaptive = {}, [], before, None
    if patches and before["ok"] and before["ng"]:
        options = (dict(adaptive_budget=adaptive_budget, evidence_id=before["evidence_id"])
                   if adaptive_budget else dict(patches=patches))
        result = complete(jobs, service.submit(jobs, sid, expected_context=before["context_id"], **options))
        report = service.get(sid, result["experiment_id"])
        if adaptive_budget:
            adaptive = {k: report["adaptive"][k] for k in ("budget", "used", "rounds", "stop")}
        trials = [{k: row[k] for k in ("index", "changes", "fp", "fn")} for row in report["rows"]]
        if report["recommended"] is not None:
            service.adopt(sid, report["id"])
            changes = next(row["changes"] for row in trials if row["index"] == report["recommended"])
            after = retest()

    experience = replay(service, jobs, pid, sid, after)
    # Only expose holdout outcomes after selection. No retry based on the holdout.
    baseline = service.vision.get_run(before["run_id"])
    selected = service.vision.get_run(after["run_id"])
    test_id, old = independent(baseline.params)
    new = independent(selected.params)[1] if changes else old
    batches = batch_report(service.vision, test_id, before["run_id"])
    comparison = batches["comparison"]
    drift = dict(gray_tv=comparison["gray_tv"], shared=comparison["shared"],
                 tune_sampled=batches["baseline"]["sampled"], test_sampled=batches["current"]["sampled"],
                 delta={k: comparison["delta"][k] for k in ("median_gray", "bright_fraction",
                                                            "dark_fraction", "highlight_rate", "median_focus")})

    def tuning(review):
        gate = review["gate"]
        return dict(gate=gate["status"], fp=gate["candidate"]["fp"], fn=gate["candidate"]["fn"])

    return dict(
        model_hash=baseline.model_hash, baseline_params=baseline.params, drift=drift,
        tune=dict(ok=before["ok"], ng=before["ng"], before=tuning(before), after=tuning(after)),
        review=dict(mode="rules", roles=[r["name"] for r in joint["roles"]], decision=joint["decision"],
                    strategy=before["strategy"],
                    imaging=[dict(kind=g["kind"], **sample["image_quality"])
                             for g in before.get("diagnosis", {}).get("groups", [])
                             for sample in g["examples"] if "image_quality" in sample],
                    gate=joint["plan"]["gate_status"], candidates=patches),
        workflow=dict(trials=trials, candidate_count=max(0, len(trials) - 1), changes=changes,
                      experience_replay=experience, adaptive=adaptive),
        test=dict(before=old, after=new, delta_fp=new["fp"] - old["fp"], delta_fn=new["fn"] - old["fn"],
                  regressed=any(new[k] > old[k] for k in ("fp", "fn"))),
    )


def run_case(name, manifest=None, *, adaptive_budget=None):
    with TemporaryDirectory(prefix="iva-bench-") as temp:
        root = Path(temp)
        projects = ProjectStore(root)
        solutions = SolutionStore(projects)
        vision = VisionRunner(projects, RunStore(projects), VisionModelRegistry(root))
        service = Experiments(solutions, vision, "default")
        pid = projects.create("benchmark", {
            "workpiece": "离线基准样件", "defect_types": ["图像级异常"],
            "judgement": "以 OK/NG 标签为准，调参集误检与漏检上限均为零",
            "sample_stats": "按清单分组，独立测试集不参与调参",
        }).id
        splits, digest = prepare(projects.workspace(pid), root, name, manifest)
        sid = solutions.create(pid, "benchmark", SPEC).id
        jobs = JobManager(max_workers=2, state_dir=root / "jobs")
        try:
            return dict(case=name, dataset_hash=digest, **evaluate(service, jobs, pid, sid, splits, adaptive_budget))
        finally:
            jobs.shutdown(wait=True)


def main():
    parser = argparse.ArgumentParser(description="离线工业视觉基准，默认运行全部合成场景")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--manifest", type=Path)
    source.add_argument("--case", choices=CASES)
    parser.add_argument("--output", type=Path, help="另存 JSON 报告")
    parser.add_argument("--adaptive-budget", type=int, choices=range(1, 9), help="启用多轮调参，指定每个场景的候选上限")
    args = parser.parse_args()
    try:
        names = ["external"] if args.manifest else ([args.case] if args.case else CASES)
        cases = [run_case(name, args.manifest, adaptive_budget=args.adaptive_budget) for name in names]
        report = dict(schema=6, model=MODEL, adaptive_budget=args.adaptive_budget, cases=cases)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8") as stream:
                json.dump(report, stream, ensure_ascii=False, indent=2)
                stream.write("\n")
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
    print("case          tune FP/FN      test FP/FN      candidates  gate  test regression")
    for row in cases:
        def pair(split):
            return " -> ".join(f"{v['fp']}/{v['fn']}" for v in (split["before"], split["after"]))
        print(f"{row['case']:13} {pair(row['tune']):15} {pair(row['test']):15} "
              f"{row['workflow']['candidate_count']:10}  {row['tune']['after']['gate']:4}  {row['test']['regressed']}")


if __name__ == "__main__":
    main()

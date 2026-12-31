"""Resolve explicit references in a saved page. Never promote prose to evidence."""

from .job_evidence import verify_job_evidence
from .runs import inspection_scope
from .util import stable_hash
from .vision.runner import verified_run


_MAX_CHECKS = 4


def _version(agent, pid, uid, sid, version):
    solution = agent.solutions.get(sid, user_id=uid)
    if (solution.id, solution.project_id, solution.owner) != (sid, pid, uid):
        raise KeyError(sid)
    snapshot = agent.solutions.get_version(sid, version, user_id=uid)
    if (snapshot.solution_id != sid or snapshot.version != version
            or snapshot.spec_hash != stable_hash(snapshot.spec)):
        raise ValueError("方案版本不一致")
    return solution, snapshot


def _run(agent, pid, uid, rid):
    record = agent.runs.get(rid, user_id=uid)
    if (record.id, record.project_id, record.owner) != (rid, pid, uid):
        raise KeyError(rid)
    project = agent.projects.get(pid, owner=uid)
    if record.scope_hash != inspection_scope(project.spec):
        raise ValueError("工况已变化")
    if record.solution_id is None:
        record = agent.vision.verify_background_run(rid, project_id=pid, user_id=uid, expected={})
        detail = "已核验运行输入和模型，未绑定方案"
    else:
        solution, snapshot = _version(agent, pid, uid, record.solution_id, record.solution_version)
        record = verified_run(agent.runs, agent.vision.registry, pid, snapshot, uid, run_id=rid)
        if record is None:
            raise ValueError("运行与方案、模型或输入不一致")
        if snapshot.version != solution.version:
            return "historical", f"运行使用 v{snapshot.version}，当前为 v{solution.version}"
        detail = f"已核验运行输入、模型和方案 v{snapshot.version}"
    return "verified", f"{detail}，共 {len(record.results)} 张，NG {sum(r['verdict'] == 'NG' for r in record.results)} 张"


def _check(agent, pid, uid, ref, version, jobs):
    if ref.startswith("run_"):
        return _run(agent, pid, uid, ref)
    if ref.startswith("sol_"):
        if version is None:
            return "mentioned", "未指定方案版本"
        solution, _ = _version(agent, pid, uid, ref, version)
        if version != solution.version:
            return "historical", f"已核验历史快照，当前为 v{solution.version}"
        return "verified", "已核验当前方案快照"
    job = jobs.get(ref)
    if not job:
        return "mentioned", "未找到可核验的实验任务"
    proof = verify_job_evidence(agent, job, project_id=pid, user_id=uid)
    if proof.get("experiment_id") != ref or not proof.get("verified"):
        raise ValueError("实验任务不匹配")
    return "verified", "已核验实验报告、回归集和试跑记录"


def read_history(agent, pid, uid, sid, number, offset=0):
    page = agent.sessions.read_message(pid, sid, number, user_id=uid, offset=offset)
    refs = page.pop("mentions")
    checks = refs[:_MAX_CHECKS]
    jobs = {}
    if any(ref.startswith("exp_") for ref, _ in checks):
        for job in agent.jobs.list(owner=uid, kind="experiment", metadata={"project_id": pid}, limit=None):
            if isinstance(job.result, dict) and isinstance(job.result.get("experiment_id"), str):
                jobs[job.result["experiment_id"]] = job
    page["references"] = []
    page["unchecked_count"] = len(refs) - len(checks)
    for ref, version in checks:
        try:
            status, detail = _check(agent, pid, uid, ref, version, jobs)
        except KeyError:
            status, detail = "mentioned", "未找到本项目可核验的记录"
        except (ValueError, TypeError, OSError, AttributeError, IndexError):
            status, detail = "invalid", "校验未通过，请重新核对版本、模型与输入"
        page["references"].append(dict(id=ref, version=version, status=status, detail=detail))
    return page

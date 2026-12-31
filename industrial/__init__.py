"""工业智能体应用层。"""

from .project import Project, ProjectStore
from .runs import RunRecord, RunStore
from .solution import Artifact, Solution, SolutionStore, SolutionVersion

def __getattr__(name: str):
    if name == "IndustrialAgent":
        from .agent import IndustrialAgent
        return IndustrialAgent
    raise AttributeError(name)


__all__ = [
    "IndustrialAgent",
    "Project",
    "ProjectStore",
    "RunRecord",
    "RunStore",
    "Solution",
    "SolutionStore",
    "SolutionVersion",
    "Artifact",
]

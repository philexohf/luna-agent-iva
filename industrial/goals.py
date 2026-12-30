"""Bounded regression objectives. Only verified, retained samples count."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class RegressionGoal:
    max_fn: int
    max_fp: int

    @classmethod
    def parse(cls, value, labels):
        if not isinstance(value, dict) or set(value) != {"max_fn", "max_fp"}:
            raise ValueError("回归目标必须同时指定 max_fn 和 max_fp")
        counts = list(labels.values())
        for key, verdict in (("max_fn", "NG"), ("max_fp", "OK")):
            if type(value[key]) is not int or not 0 <= value[key] <= counts.count(verdict):
                raise ValueError(f"{key} 必须是 0 至 {counts.count(verdict)} 的整数")
        return cls(**value)

    def evaluate(self, labels, errors):
        fn = sum(labels[path] == "NG" for path in errors)
        fp = len(errors) - fn
        return dict(**asdict(self), fn=fn, fp=fp,
                    met=fn <= self.max_fn and fp <= self.max_fp)

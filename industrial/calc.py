"""计算工具：符号计算与受限代码执行（17.0，移植自 luna-agent 的 math/code）。

## 为什么需要

实测现场：智能体推导 STAG 的定理 1 时**手算错了** —— 一阶矩公式记错，
E_P[X] 算成 0.828（实际 0.317），方差算成 0.426（实际 1.010），
于是得出「定理右边为负、定理不成立」的错误结论。
（方向判断是对的：换 300 组参数抽样确认约 30% 违反，但它给的具体数字全错。）

根因不是它不聪明，是**当时没有能算数的工具**：
- `verify_proof_steps` 只验**精确代数等式**，不接受数值近似；
- 含 erf 的积分被 sympy 判为 `NonElementaryIntegral`，工具直接报错；
- 于是它「改用数值代入直接算」——**改成了手算**。

本模块补上这个缺口：`math_calc` 做符号计算，`run_python_code` 做数值计算。

## 🔴 红线：这个工具只用于验算，不用于跑实验

`run_python_code` 是本项目第一个「执行任意代码」的能力。虽然 AST 白名单很严，
但科研代码天然需要 numpy/scipy，能力远大于 `math`。

**跑实验必须走 `train_run`**：它需要方案、审批、seed，判定由 `judge_claim` 纯数据计算。
若允许用 `run_python_code` 启动训练，就等于开了一条绕过成本闸门与审批的后门。

这条红线**不在代码里强制**（用户当前选择「先放宽能力、后验证限制」），
但必须在工具描述与系统提示里写明 —— 且已登记为待收紧项。
"""

from __future__ import annotations

import ast
import re
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any

# ═══════════════════════════════════════════════════════════════════════
# 一、符号计算（sympy）
# ═══════════════════════════════════════════════════════════════════════

#: 支持的运算。`evalf` 与 `integrate` 是关键 —— 前者给数值，
#: 后者让「把积分算出来」变成一次工具调用而不是一段手推。
OPERATIONS = (
    "simplify", "evalf", "integrate", "diff", "limit",
    "solve", "factor", "expand", "series",
)


def _sympy():
    try:
        import sympy
    except ImportError as exc:  # pragma: no cover - 环境问题
        raise RuntimeError("缺少 sympy，无法做符号计算（pip install sympy）") from exc
    return sympy


def parse_expr_text(text: str):
    """把表达式文本解析成 sympy 表达式。

    `a = b` 形式的方程转为 `a - b`（求零点即解方程）。
    """
    sp = _sympy()
    text = (text or "").strip()
    if "=" in text and not text.startswith("="):
        lhs, rhs = text.split("=", 1)
        return sp.sympify(lhs) - sp.sympify(rhs)
    return sp.sympify(text)


def _fmt_number(value: Any, digits: int = 12) -> str:
    """数值格式化：去掉 sympy Float 的尾随零（`30.0000000000000` 易被照抄）。"""
    s = str(value)
    if "e" in s.lower():
        return s
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s


def math_calc(expression: str, operation: str = "simplify",
              variable: str = "", at: str = "") -> dict[str, Any]:
    """sympy 计算。返回 {ok, result} 或 {ok: False, error}。

    `operation` 见 `OPERATIONS`。`integrate` 支持定积分：
    `expression` 写成 `x**2`，配 `variable="x"` 与 `at="-4,4"` 即算定积分。
    """
    if not (expression or "").strip():
        return {"ok": False, "error": "缺少 expression"}
    op = (operation or "simplify").strip().lower()
    if op not in OPERATIONS:
        return {"ok": False, "error": f"不支持的 operation：{op}",
                "note": f"可用：{', '.join(OPERATIONS)}"}
    sp = _sympy()
    try:
        expr = parse_expr_text(expression)
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"无法解析表达式：{exc}"}

    try:
        if op == "evalf":
            return {"ok": True, "result": _fmt_number(expr.evalf(12))}

        if op in ("integrate", "diff", "limit", "series"):
            # 变量选择：显式给 > 表达式里唯一的自由符号 > x
            free = sorted(expr.free_symbols, key=lambda s: s.name)
            if variable.strip():
                var = sp.Symbol(variable.strip())
            elif len(free) == 1:
                var = free[0]
            else:
                var = sp.Symbol("x")

            if op == "integrate":
                bounds = [b.strip() for b in (at or "").split(",") if b.strip()]
                if len(bounds) == 2:
                    lo, hi = (sp.oo if bounds[0] in ("inf", "+inf") else
                              -sp.oo if bounds[0] == "-inf" else sp.sympify(bounds[0])), \
                             (sp.oo if bounds[1] in ("inf", "+inf") else
                              -sp.oo if bounds[1] == "-inf" else sp.sympify(bounds[1]))
                    res = sp.integrate(expr, (var, lo, hi))
                else:
                    res = sp.integrate(expr, var)
                return _integrate_result(res, expression, var, at)

            if op == "diff":
                order = int(at) if (at or "").strip().isdigit() else 1
                return {"ok": True, "result": str(sp.diff(expr, var, order))}

            if op == "limit":
                pt = sp.sympify(at or "0")
                return {"ok": True, "result": str(sp.limit(expr, var, pt))}

            # series
            n = int(at) if (at or "").strip().isdigit() else 6
            return {"ok": True, "result": str(sp.series(expr, var, 0, n))}

        if op in ("solve",):
            free = sorted(expr.free_symbols, key=lambda s: s.name)
            if not free:
                return {"ok": True, "result": str(expr),
                        "note": "表达式无自由符号，没有可解的未知数"}
            if len(free) == 1:
                sol = sp.solve(expr, free[0])
                return {"ok": True, "result": "; ".join(str(s) for s in sol) or "无解"}
            sol = sp.solve(expr, free, dict=True)
            return {"ok": True, "result": "; ".join(str(d) for d in sol) or "无解"}

        # simplify / factor / expand
        fn = {"simplify": sp.simplify, "factor": sp.factor, "expand": sp.expand}[op]
        return {"ok": True, "result": str(fn(expr))}

    except Exception as exc:  # noqa: BLE001 - 数学库异常种类繁多，统一转成可读错误
        return {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "note": "符号积分无法求出初等原函数时（如含 erf 的积分），"
                    "改用 run_python_code 做数值积分。",
        }


#: 符号积分拿不到数字时的替代路径。**必须给出可照抄的代码**——
#: 只说"改用数值积分"模型会去手算，那正是实测踩过的坑。
_NUMERIC_HINT = (
    "改用 run_python_code 做数值积分，例如：\n"
    "  from scipy import integrate\n"
    "  integrate.quad(lambda x: <被积函数>, <下界>, <上界>)"
)


def _integrate_result(res: Any, expression: str, var: Any, at: str) -> dict[str, Any]:
    """积分结果的收尾：未求出的积分要**明确说出来**，并给出替代路径。

    实测教训：sympy 对含 erf 的积分返回 `Integral(...)` 对象而不是报错，
    若原样返回字符串，模型会以为「算出来了」。
    """
    sp = _sympy()
    text = str(res)
    still_has_integral = isinstance(res, sp.Integral) or "Integral(" in text

    payload: dict[str, Any] = {"ok": True, "result": text}

    # 两种"看着算出来了、其实拿不到数"的情形，都必须说清楚：
    #   1. 返回 Integral(...) —— 根本没积出来；
    #   2. 积成了特殊函数（Si / gamma / erfi / li …）—— 形式上是闭式，
    #      但调用方想要的通常是**数字**，而这些函数未必能直接 evalf。
    numeric_ok = True
    if not still_has_integral:
        try:
            res.evalf(12)
        except Exception:  # noqa: BLE001
            numeric_ok = False

    if still_has_integral:
        payload["warning"] = (
            "积分未被求出（sympy 保留了 Integral 形式）。这不等于算错——"
            "是该积分没有初等原函数。"
        )
        payload["note"] = _NUMERIC_HINT
    elif not numeric_ok:
        payload["warning"] = "结果含特殊函数，无法直接数值化。"
        payload["note"] = _NUMERIC_HINT
    else:
        # 能数值化就顺手给出小数——省得调用方再调一次 evalf
        payload["numeric"] = _fmt_number(res.evalf(12))
    return payload


# ═══════════════════════════════════════════════════════════════════════
# 二、受限代码执行
# ═══════════════════════════════════════════════════════════════════════

#: 输出封顶。超了就杀进程——死循环海量打印不该把内存吃干。
MAX_OUTPUT_CHARS = 8000

#: 默认超时（秒）。科研验算里数值积分/符号推导比练习题慢，给足时间。
DEFAULT_TIMEOUT = 30

#: 内存上限。**比教学版（1.5GB）放宽到 4GB**：
#: numpy/scipy 的数组操作天然吃内存，1.5GB 跑中等规模数值积分会 OOM。
MAX_MEMORY_BYTES = 4 * 1024 * 1024 * 1024

#: 允许导入的模块（**已按用户要求放宽到含 numpy/scipy/pandas**）。
#:
#: 权衡说明：numpy/scipy 自身有 `np.load` 之类的文件读取，但它们**无法绕过
#: builtins 的 open**，所以下面的 _BLOCKED_NAMES 仍然有效兜底。
#: 放宽是为了让「数值积分/矩阵运算/数据统计」这类科研验算真的能跑。
ALLOWED_IMPORTS = {
    # 纯计算标准库
    "math", "cmath", "random", "statistics", "decimal", "fractions",
    "itertools", "functools", "collections", "operator", "bisect", "heapq",
    "json", "copy", "re", "string", "datetime", "time", "textwrap", "typing",
    # 科研验算必需（17.0 放宽）
    "numpy", "scipy", "pandas", "sympy", "mpmath",
}

#: 禁止的名字：文件 / 动态执行 / 逃逸辅助。
#:
#: **`open` 留在这里是最后一道防线**——即使 numpy 能读文件，
#: 也无法通过 builtins 拿到句柄。要读项目文件请用 read_project_file（有路径校验）。
BLOCKED_NAMES = {
    "open", "eval", "exec", "compile", "__import__", "breakpoint",
    "getattr", "setattr", "delattr", "globals", "locals", "vars",
    "exit", "quit", "__builtins__", "__file__", "__loader__", "__spec__",
}

#: 禁止的属性/方法名。**支持末尾通配符**（`to_*` 见 `match_wildcard_attr`）。
#:
#: **放宽 numpy/pandas 后必须补这一道**（实测漏洞：`np.save("/tmp/x.npy")`
#: 与 `df.to_csv("/tmp/x.csv")` 都能写盘——`open` 封住了 builtins，
#: 但这些库自带 IO 方法，绕过去了）。
#: 本工具只做**内存里的验算**，读写文件请走项目文件工具（有路径校验）。
BLOCKED_ATTRS = {
    # pandas / numpy 磁盘 IO
    "to_csv", "to_json", "to_excel", "to_parquet", "to_pickle", "to_hdf",
    "read_csv", "read_json", "read_excel", "read_pickle", "read_sql",
    "read_table", "read_parquet", "read_hdf",
    "savetxt", "loadtxt", "genfromtxt", "fromfile", "tofile",
    "save", "load", "savez", "savez_compressed", "savemat", "loadmat",
    "savefig",
    # 18.3：**mmap 级别的读不经过 builtins.open**——`np.memmap` 实测能读
    # `C:/Windows/win.ini`。封 open 的思路在这里失效（numpy 在 C 层开文件），
    # 所以这几个 numpy 文件入口必须单独封。
    "memmap", "recfromcsv", "DataSource", "fromregex",
    # 18.3：DataFrame 的导出面。`to_csv` 封了但 `to_html` / `to_markdown`
    # 一样能把整表导成字符串；同族方法每个 pandas 版本都在增加，
    # 所以用通配符收敛（见 `match_wildcard_attr`）。
    "to_*",
    # 进程 / 系统
    "system", "popen", "spawn", "execv", "execve", "fork",
    "remove", "unlink", "rename", "rmdir", "chdir", "mkdir", "makedirs",
    "environ", "getenv", "putenv",
    # 网络
    "socket", "connect", "urlopen", "urlretrieve", "request",
    # 18.3：**把属性名当数据传**的三个 helper。静态检查看的是 AST 形状，
    # 而这三个函数的参数是字符串——`operator.methodcaller("__subclasses__")`
    # 在 AST 上只是一个普通 Constant，dunder 检查完全跳过（实测拿到 298 个子类）。
    # 属性名还能运行时拼（`chr(95)*2`），静态检查无论如何预判不了，只能封函数本身。
    "methodcaller", "attrgetter", "itemgetter",
}

#: `to_*` 通配符的**白名单例外**：这些是纯内存转换，验算要用，不能封。
#: 例如 `df.to_numpy()` / `df.to_dict()` 是取数据，不是导出。
_WILDCARD_ALLOWED: dict[str, frozenset[str]] = {
    "to_*": frozenset({"to_numpy", "to_dict", "to_list", "to_frame", "to_period",
                       "to_timestamp", "to_datetime", "to_numeric", "to_set"}),
}


def match_wildcard_attr(attr: str) -> str | None:
    """把属性名与 `BLOCKED_ATTRS` 比对，返回命中的模式（未命中返回 None）。

    精确名单维护不住「同族方法」——`df.to_csv` 封了还会有 `to_html`、
    明年还会有 `to_新格式`。所以支持末尾 `*`：`to_*` 命中所有 `to_` 开头的方法，
    再由 `_WILDCARD_ALLOWED` 放行其中纯内存的那几个。
    """
    if attr in BLOCKED_ATTRS:
        return attr
    for pattern in BLOCKED_ATTRS:
        if not pattern.endswith("*"):
            continue
        if attr.startswith(pattern[:-1]) and attr not in _WILDCARD_ALLOWED.get(pattern, frozenset()):
            return pattern
    return None


#: 字符串字面量里出现 dunder 形态即判违规。
#:
#: 这是封 `methodcaller` 之外的**第二道**：属性名可以拆开拼
#: （`"__sub" + "classes__"`），这时 AST 上是两段普通字符串，检查不到；
#: 但「完整 dunder 名作为字面量出现」仍然拦得住。
_DUNDER_LITERAL = re.compile(r"^__\w+__$")


def validate_code(code: str) -> str | None:
    """AST 白名单校验。通过返回 None，否则返回原因。

    **不只看 import**：dunder 逃逸链 `().__class__.__mro__[1].__subclasses__()`
    能拿到任意类进而执行系统命令，所以属性访问也要封。
    """
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return f"语法错误：{exc.msg}（第 {exc.lineno} 行）"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in ALLOWED_IMPORTS:
                    return (f"禁止导入 {alias.name}。允许："
                            f"{', '.join(sorted(ALLOWED_IMPORTS))}")
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                return "禁止相对导入"
            root = (node.module or "").split(".")[0]
            if root not in ALLOWED_IMPORTS:
                return (f"禁止导入 {node.module}。允许："
                        f"{', '.join(sorted(ALLOWED_IMPORTS))}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in BLOCKED_NAMES:
                return f"禁止调用 {node.func.id}（文件/动态执行/逃逸辅助）"
            if isinstance(node.func, ast.Attribute):
                if node.func.attr.startswith("__") and node.func.attr.endswith("__"):
                    return f"禁止调用 .{node.func.attr}（dunder 逃逸链）"
                hit = match_wildcard_attr(node.func.attr)
                if hit is not None:
                    return (f"禁止调用 .{node.func.attr}"
                            "（验算工具不读写文件/网络；读文件用 read_project_file）")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") and node.attr.endswith("__"):
                return f"禁止访问 .{node.attr}（dunder 逃逸链）"
            hit = match_wildcard_attr(node.attr)
            if hit is not None:
                return f"禁止访问 .{node.attr}（验算工具不读写文件/网络）"
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            # 18.3：dunder 名字作为**字符串字面量**出现同样违规。
            # 起因是 `operator.methodcaller("__subclasses__")` 完全绕过了
            # `ast.Attribute` 检查（属性名变成了数据）。封掉 methodcaller 是主修法，
            # 这条是补充：即便有人用别的途径把名字送进去，字面量形态也过不了。
            if _DUNDER_LITERAL.match(node.value):
                return (f"字符串中禁止出现 dunder 名 {node.value!r}"
                        "（可用它绕过属性访问检查）")
        elif isinstance(node, ast.Name) and node.id in BLOCKED_NAMES:
            return f"禁止访问 {node.id}"
    return None


def run_python_code(code: str, input_text: str = "",
                    timeout: int = DEFAULT_TIMEOUT) -> tuple[bool, str]:
    """在子进程里跑一段受限 Python。返回 (ok, 输出或错误摘要)。

    **用宿主解释器**（`sys.executable`）：与 `train_run` 的环境一致，
    否则「我在这儿算出来了、训练时却报没装 scipy」这种事会让人怀疑工具。

    输出用双线程增量读 + 封顶：`subprocess.run(capture_output=True)` 是无界缓冲，
    死循环打印会在超时前先把内存吃光。
    """
    from ..engine.process_guard import apply_process_memory_limit

    reason = validate_code(code)
    if reason is not None:
        return False, f"[blocked] {reason}"

    with tempfile.TemporaryDirectory(prefix="sci_calc_") as tmp:
        path = Path(tmp) / "calc.py"
        path.write_text(code, encoding="utf-8")
        proc = subprocess.Popen(
            [sys.executable, str(path)],
            cwd=tmp,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        try:
            apply_process_memory_limit(proc, MAX_MEMORY_BYTES)
        except Exception:  # noqa: BLE001 - 限制设不上不该让验算失败
            pass

        collected: list[str] = []
        total = [0]
        lock = threading.Lock()

        def _drain(stream: Any) -> None:
            for chunk in iter(lambda: stream.read(256), ""):
                with lock:
                    if total[0] < MAX_OUTPUT_CHARS:
                        collected.append(chunk)
                        total[0] += len(chunk)
                if total[0] >= MAX_OUTPUT_CHARS:
                    try:
                        proc.kill()
                    except Exception:  # noqa: BLE001
                        pass
                    return

        t_out = threading.Thread(target=_drain, args=(proc.stdout,), daemon=True)
        t_err = threading.Thread(target=_drain, args=(proc.stderr,), daemon=True)
        t_out.start()
        t_err.start()
        if input_text:
            try:
                proc.stdin.write(input_text)
                proc.stdin.flush()
            except (BrokenPipeError, OSError):
                pass
        try:
            proc.stdin.close()
        except (BrokenPipeError, OSError):
            pass

        timed_out = False
        try:
            proc.wait(timeout=max(1, int(timeout)))
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                proc.kill()
            except Exception:  # noqa: BLE001
                pass
            proc.wait(timeout=5)
        t_out.join(timeout=2)
        t_err.join(timeout=2)

    text = "".join(collected).strip()
    if timed_out:
        return False, f"[timeout] 超过 {timeout}s 被终止。已输出：\n{text}"
    if total[0] >= MAX_OUTPUT_CHARS:
        text += f"\n...（输出超过 {MAX_OUTPUT_CHARS} 字，已截断）"
    if proc.returncode != 0:
        return False, f"[error] 退出码 {proc.returncode}\n{text}"
    return True, text or "（无输出）"


def describe_kinds() -> str:
    """给工具描述用的一行能力摘要。"""
    return "符号计算：" + " / ".join(OPERATIONS)

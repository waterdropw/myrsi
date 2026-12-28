"""沙盒执行器：受限 subprocess 运行不可信代码（验证门 L1/L2 的执行底座）。

- `-I` 隔离模式：忽略用户 site-packages 与环境变量
- POSIX 下通过 preexec_fn 施加资源限制（内存 / CPU 时间）
- 网络隔离说明：M2 阶段依赖代码规范约束（Prompt 禁止网络访问），
  P1 后期切换 Docker 后端时彻底隔离（见 docs/IMPLEMENTATION_DESIGN.md 3.2）
"""

from __future__ import annotations

import resource
import subprocess
import sys
from dataclasses import dataclass


@dataclass(frozen=True)
class RunResult:
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool


def _limit_resources(mem_mb: int = 512, cpu_seconds: int = 60) -> None:  # pragma: no cover
    """子进程资源上限（仅 POSIX，macOS/Linux）。"""
    mem = mem_mb * 1024 * 1024
    try:
        resource.setrlimit(resource.RLIMIT_AS, (mem, mem))
    except (ValueError, OSError, RuntimeError):
        pass  # 某些平台 RLIMIT_AS 不可设，退化为仅靠超时
    try:
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds + 2))
    except (ValueError, OSError, RuntimeError):
        pass


def run_script(code: str, timeout: float = 30.0, mem_mb: int = 512) -> RunResult:
    """在沙盒中运行一段 Python 脚本，捕获退出码与输出。"""
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", code],
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
            preexec_fn=None if sys.platform == "win32" else _limit_resources,
        )
        return RunResult(proc.returncode, proc.stdout, proc.stderr, False)
    except subprocess.TimeoutExpired as exc:
        return RunResult(-1, exc.stdout or "", exc.stderr or "", True)
    except OSError as exc:  # 进程无法启动等极端情况
        return RunResult(-1, "", f"oserror: {exc}", False)

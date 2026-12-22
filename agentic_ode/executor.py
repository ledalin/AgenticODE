"""Run a generated script in a sandbox.

Generated code is untrusted, so it runs under bubblewrap with no network, no
access to the home directory (.env included), no inherited environment variables
and limits on memory, file size and process count. The only place it can write
to on disk is a fresh output folder next to the script, which also becomes its
working directory. solver.py and run.json stay outside that folder, so the script
cannot replace them with symlinks that a later run would follow.

The script is started through sandbox_runner.py, which records what its solve()
function returns. Exit code, stdout, stderr and that result are written to
run.json next to the script.
"""
import json
import logging
import os
import shutil
import signal
import stat
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import AppConfig

logger = logging.getLogger("agentic_ode.executor")

MB = 1024 * 1024   #one megabyte in bytes
MAX_LOG_CHARS = 100_000            # stdout/stderr kept in run.json (the end, where errors are)
RUNNER = Path(__file__).with_name("sandbox_runner.py")
SOLVE_RESULT_FILE = ".agentic_solve_result.json"   # written by the runner into the output folder
SANDBOX_ENV = {
    "PATH": "/usr/bin:/bin",
    "HOME": "/tmp",
    "MPLBACKEND": "Agg",       # plots can never open a window
    "MPLCONFIGDIR": "/tmp",
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
}


@dataclass(frozen=True)
class ExecResult:
    returncode: int
    timed_out: bool
    duration: float
    stdout: str
    stderr: str
    solve_calls: int          # how often the script called solve()
    solve_result: Any         # what solve() returned last; None unless the run succeeded
    output_dir: Path
    result_path: Path         # run.json

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.timed_out

    def to_dict(self) -> dict:
        return {
            "success": self.ok,
            "exit_code": self.returncode,
            "timed_out": self.timed_out,
            "duration_s": round(self.duration, 3),
            "stdout": self.stdout,
            "stderr": self.stderr,
            "solve_calls": self.solve_calls,
            "solve_result": self.solve_result,
        }


def failure_reason(result: ExecResult, cfg: AppConfig) -> str | None:
    """One sentence saying why a run failed, for the coder to act on; None if it worked.

    Only covers what the script's author could observe themselves (crash, timeout,
    solve() not usable), never whether the solution is correct.
    """
    if result.timed_out:
        return (f"The script was killed because it ran longer than the time limit of "
                f"{cfg.exec_timeout} seconds.")
    code = result.returncode
    if code != 0:
        number = -code if code < 0 else code - 128     # killed by a signal: -N, or 128+N via bwrap
        try:
            name = signal.Signals(number).name
        except ValueError:
            return f"The script exited with exit code {code}."
        return (f"The script was killed by signal {name}. The limits are {cfg.exec_memory_mb} MB "
                f"of memory and {cfg.exec_file_mb} MB per written file.")
    if result.solve_calls == 0:
        return ("The script ran without errors but never called the top-level solve() function. "
                "It must call solve(t_eval) when it is run.")
    if not isinstance(result.solve_result, dict):
        return (f"solve() returned a {type(result.solve_result).__name__}, "
                f"but it must return the dict described in the template.")
    return None


def _sandbox_command(script: Path, output_dir: Path, cfg: AppConfig) -> list[str]:    #construct list of command line arguments will be passed to subprocess.Popen()
    bwrap, prlimit = shutil.which("bwrap"), shutil.which("prlimit")
    if not bwrap or not prlimit:
        raise RuntimeError(
            "Refusing to run generated code without a sandbox: bwrap and prlimit are required "
            "(on Ubuntu: sudo apt install bubblewrap util-linux).")

    python = Path(cfg.python_executable)
    command = [bwrap, "--unshare-all", "--die-with-parent"]
    for path in ("/usr", "/bin", "/lib", "/lib64", "/etc/ld.so.cache", "/etc/fonts",
                 python.parent.parent,            # the virtual environment
                 python.resolve().parent.parent):  # the Python it was created from
        command += ["--ro-bind-try", str(path), str(path)]
    command += [
        "--proc", "/proc",
        "--dev", "/dev",
        "--tmpfs", "/tmp",
        "--ro-bind", str(RUNNER), str(RUNNER),
        "--ro-bind", str(script), str(script),
        "--bind", str(output_dir), str(output_dir),
        "--chdir", str(output_dir),
        prlimit,
        f"--as={cfg.exec_memory_mb * MB}",
        f"--fsize={cfg.exec_file_mb * MB}",
        f"--nproc={cfg.exec_max_procs}",
        "--core=0",
        str(python), "-I", str(RUNNER), str(script), str(output_dir / SOLVE_RESULT_FILE),
    ]
    return command


def _read_log(f) -> str:
    f.seek(0)
    text = f.read().decode(errors="replace")
    if len(text) > MAX_LOG_CHARS:
        text = f"[... {len(text) - MAX_LOG_CHARS} characters truncated ...]\n" + text[-MAX_LOG_CHARS:]
    return text


def read_untrusted_bytes(path: Path, max_bytes: int | None = None) -> bytes | None:
    """Read a file the sandboxed script could have tampered with: refuse symlinks
    (which could point at e.g. ~/.ssh), anything that is not a regular file, and
    files larger than max_bytes."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError:
        return None
    with os.fdopen(fd, "rb") as f:
        info = os.fstat(f.fileno())
        if not stat.S_ISREG(info.st_mode):
            return None
        if max_bytes is not None and info.st_size > max_bytes:
            return None
        return f.read()


def _read_untrusted_file(path: Path) -> str | None:
    data = read_untrusted_bytes(path)
    return None if data is None else data.decode(errors="replace")


PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def read_plots(output_dir: Path, max_plots: int = 4, max_mb: int = 5) -> list[tuple[str, bytes]]:
    """The PNG plots a run wrote into its output folder, as (file name, bytes),
    sorted by name. Skips anything that is not a real, reasonably small PNG file."""
    plots = []
    for path in sorted(Path(output_dir).glob("*.png")):
        data = read_untrusted_bytes(path, max_bytes=max_mb * MB)
        if data and data.startswith(PNG_SIGNATURE):
            plots.append((path.name, data))
        if len(plots) == max_plots:
            break
    return plots


def _read_solve_result(output_dir: Path) -> dict:
    path = output_dir / SOLVE_RESULT_FILE
    text = _read_untrusted_file(path)
    path.unlink(missing_ok=True)
    try:
        return json.loads(text) if text else {}
    except json.JSONDecodeError:
        return {}


def run_script(script: Path, cfg: AppConfig) -> ExecResult:
    """Run `script` in the sandbox and wait for it, killing it after cfg.exec_timeout.

    Writes run.json next to the script; files the script creates end up in the
    `output` folder next to it. A failing script is not an error here: check
    ExecResult.ok.
    """
    script = Path(script).resolve()
    # The script's folder gets a writable mount, so it must never be anything but a run folder.
    if not script.is_relative_to(cfg.runs_dir.resolve()):
        raise ValueError(f"{script} is not inside the runs folder {cfg.runs_dir}.")

    output_dir = script.parent / "output"
    shutil.rmtree(output_dir, ignore_errors=True)
    output_dir.mkdir()
    command = _sandbox_command(script, output_dir, cfg)

    logger.info("running %s (timeout %ds)", script, cfg.exec_timeout)
    start = time.perf_counter()
    timed_out = False
    # Temporary files rather than pipes: the sandbox's file-size limit bounds them,
    # and a script printing a lot can never block on a full pipe.
    with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
        # start_new_session puts everything the script starts in one process group to kill.
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
                                   env=SANDBOX_ENV, start_new_session=True)
        try:
            process.wait(timeout=cfg.exec_timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        duration = time.perf_counter() - start
        stdout_text, stderr_text = _read_log(stdout), _read_log(stderr)
    logger.info("finished with exit code %d in %.1fs%s", process.returncode, duration,
                " (timed out)" if timed_out else "")

    solve = _read_solve_result(output_dir)
    ok = process.returncode == 0 and not timed_out
    result = ExecResult(
        returncode=process.returncode, timed_out=timed_out, duration=duration,
        stdout=stdout_text, stderr=stderr_text,
        solve_calls=solve.get("calls", 0) if isinstance(solve.get("calls"), int) else 0,
        solve_result=solve.get("result") if ok else None,
        output_dir=output_dir, result_path=script.parent / "run.json",
    )
    result.result_path.write_text(json.dumps(result.to_dict(), indent=2))
    return result

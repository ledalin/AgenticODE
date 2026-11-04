"""Run a generated script in a sandbox.

Generated code is untrusted, so it runs under bubblewrap with no network, no
access to the home directory (.env included), no inherited environment variables
and limits on memory, file size and process count. The only place it can write
to on disk is a fresh output folder next to the script, which also becomes its
working directory. solver.py and the logs stay outside that folder, so the script
cannot replace them with symlinks that a later run would follow.
"""
import logging
import os
import shutil
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from .config import AppConfig

logger = logging.getLogger("athena_ode.executor")

MB = 1024 * 1024   #one megabyte in bytes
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
    stdout_path: Path
    stderr_path: Path
    output_dir: Path

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.timed_out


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
        "--ro-bind", str(script), str(script),
        "--bind", str(output_dir), str(output_dir),
        "--chdir", str(output_dir),
        prlimit,
        f"--as={cfg.exec_memory_mb * MB}",
        f"--fsize={cfg.exec_file_mb * MB}",
        f"--nproc={cfg.exec_max_procs}",
        "--core=0",
        str(python), "-I", str(script),
    ]
    return command


def run_script(script: Path, cfg: AppConfig) -> ExecResult:
    """Run `script` in the sandbox and wait for it, killing it after cfg.exec_timeout.

    stdout and stderr go to <script>.out and <script>.err; files the script
    creates end up in the `output` folder next to it. A failing script is not an
    error here: check ExecResult.ok.
    """
    script = Path(script).resolve()
    # The script's folder gets a writable mount, so it must never be anything but a run folder.
    if not script.is_relative_to(cfg.runs_dir.resolve()):
        raise ValueError(f"{script} is not inside the runs folder {cfg.runs_dir}.")

    output_dir = script.parent / "output"
    shutil.rmtree(output_dir, ignore_errors=True)
    output_dir.mkdir()
    command = _sandbox_command(script, output_dir, cfg)
    stdout_path, stderr_path = script.with_suffix(".out"), script.with_suffix(".err")

    logger.info("running %s (timeout %ds)", script, cfg.exec_timeout)
    start = time.perf_counter()
    timed_out = False
    with open(stdout_path, "w") as stdout, open(stderr_path, "w") as stderr:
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
    logger.info("finished with exit code %d in %.1fs%s", process.returncode, duration,
                " (timed out)" if timed_out else "")

    return ExecResult(process.returncode, timed_out, duration, stdout_path, stderr_path, output_dir)

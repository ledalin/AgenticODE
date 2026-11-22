"""
Each problem has an evaluator subclass that knows the correct ODE: the state
names, the initial condition and the right-hand side (and optionally the exact
solution). The reference solution is computed the time points the script's
solve() returned (run.json).

Usage on an existing run (evaluates its last attempt):
    python -m athena_ode.evaluator runs/damped_oscillator/<timestamp>
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

REF_RTOL, REF_ATOL = 1e-12, 1e-14   # reference solver tolerances


def _normalize(name) -> str:
    """'x_dot', 'xDot', "x'" -> 'xdot', so harmless spelling differences still match."""
    return re.sub(r"[^a-z0-9]", "", str(name).lower().replace("'", "dot"))


class BaseEvaluator:
    """Subclasses define the reference problem; everything else is generic."""

    states: list[str]                      # reference state names, in reference order
    aliases: dict[str, list[str]] = {}     # other accepted names, e.g. {"x_dot": ["v"]}
    t0: float = 0.0
    tol: float = 1e-4                      # max allowed error, relative to each state's magnitude

    def y0(self) -> np.ndarray:
        raise NotImplementedError

    def rhs(self, t: float, y: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def exact(self, t: np.ndarray) -> np.ndarray | None:
        """Closed-form solution with shape (n_states, len(t)), or None if there is none."""
        return None

    # --- reference -----------------------------------------------------------

    def reference_solution(self, t: np.ndarray) -> np.ndarray:
        y = self.exact(t)
        if y is not None:
            return np.asarray(y, dtype=float)
        sol = solve_ivp(self.rhs, (self.t0, t[-1]), self.y0(), method="DOP853",
                        t_eval=t, rtol=REF_RTOL, atol=REF_ATOL)
        if not sol.success:
            raise RuntimeError(f"reference solver failed: {sol.message}")
        return sol.y

    # --- checks --------------------------------------------------------------

    def _match_states(self, names) -> tuple[list[int] | None, str]:
        """Index of each reference state's row in the generated y, and how it was found."""
        if isinstance(names, list):
            lookup = {_normalize(n): i for i, n in enumerate(names)}
            rows = []
            for state in self.states:
                candidates = [state, *self.aliases.get(state, [])]
                row = next((lookup[_normalize(c)] for c in candidates if _normalize(c) in lookup), None)
                rows.append(row)
            if None not in rows:
                return rows, "by name"
            if len(names) == len(self.states):
                return list(range(len(self.states))), "by position (names did not match)"
        return None, f"cannot match {names!r} to reference states {self.states}"

    def evaluate(self, run: dict) -> dict:
        """Evaluate one run.json dict. Returns the content of evaluation.json."""
        tol = self.tol
        report = {"passed": False, "tol": tol, "reference_states": self.states, "problems": []}

        def fail(msg):
            report["problems"].append(msg)
            return report

        if not run.get("success"):
            return fail("the script did not run successfully")
        result = run.get("solve_result")
        if not isinstance(result, dict):
            return fail("solve() was not called or did not return a dict")

        # Structure of t and y.
        try:
            t = np.asarray(result.get("t"), dtype=float)
            y = np.asarray(result.get("y"), dtype=float)
        except (TypeError, ValueError) as e:
            return fail(f"t or y is not numeric: {e}")
        if y.ndim == 1:
            y = y[None, :]                      # a single state returned as a flat array
        if t.ndim != 1 or t.size < 2:
            return fail(f"t must be a 1D array with at least 2 points, got shape {t.shape}")
        if y.ndim != 2 or y.shape[1] != t.size:
            return fail(f"y has shape {y.shape}, expected (n_states, {t.size})")
        if not (np.all(np.isfinite(t)) and np.all(np.isfinite(y))):
            return fail("t or y contains NaN or inf")
        if np.any(np.diff(t) <= 0):
            return fail("t is not strictly increasing")
        if t[0] < self.t0 - 1e-12 * max(1.0, abs(self.t0)):
            return fail(f"t starts at {t[0]}, before the initial time {self.t0}")
        report["n_points"] = int(t.size)
        report["t_range"] = [float(t[0]), float(t[-1])]

        # Which generated row is which reference state.
        rows, how = self._match_states(result.get("states"))
        report["generated_states"] = result.get("states")
        report["state_matching"] = how
        if rows is None:
            return fail(how)

        # Compare. The error of each state is scaled by that state's largest
        # reference value, so states crossing zero do not blow up the error.
        y_ref = self.reference_solution(t)
        per_state = {}
        for i, (state, row) in enumerate(zip(self.states, rows)):
            scale = float(np.max(np.abs(y_ref[i]))) or 1.0
            err = np.abs(y[row] - y_ref[i]) / scale
            worst = int(np.argmax(err))
            per_state[state] = {
                "max_rel_err": float(err[worst]),
                "rms_rel_err": float(np.sqrt(np.mean(err ** 2))),  #root-mean-squared relative error
                "worst_t": float(t[worst]),
                "scale": scale,
            }
        report["errors"] = per_state
        report["max_rel_err"] = max(s["max_rel_err"] for s in per_state.values())
        report["passed"] = report["max_rel_err"] <= tol
        if not report["passed"]:
            report["problems"].append(f"max relative error {report['max_rel_err']:.3e} exceeds tol {tol:.0e}")
        return report


# --- problem-specific evaluators --------------------------------------------

class DampedOscillatorEvaluator(BaseEvaluator):
    """x'' + 2*gamma*x' + omega0^2*x = 0, x(0) = 1, x'(0) = 0 (underdamped)."""
    states = ["x", "x_dot"]
    aliases = {"x_dot": ["v", "dx", "dxdt", "velocity", "xd"]}
    gamma, omega0 = 0.1, 2.0

    def y0(self):
        return np.array([1.0, 0.0])

    def rhs(self, t, y):
        return np.array([y[1], -2 * self.gamma * y[1] - self.omega0 ** 2 * y[0]])

    def exact(self, t):
        g, w0 = self.gamma, self.omega0
        wd = np.sqrt(w0 ** 2 - g ** 2)
        decay = np.exp(-g * t)
        x = decay * (np.cos(wd * t) + g / wd * np.sin(wd * t))
        v = -decay * w0 ** 2 / wd * np.sin(wd * t)
        return np.vstack([x, v])


class DahlquistEvaluator(BaseEvaluator):
    """x' = lambda*x, x(0) = 1, lambda = -2, on [0, 5]."""
    states = ["x"]
    lam = -2.0

    def y0(self):
        return np.array([1.0])

    def rhs(self, t, y):
        return self.lam * y

    def exact(self, t):
        return np.exp(self.lam * t)[None, :]     # shape (1, len(t))


class NewtonCoolingEvaluator(BaseEvaluator):
    """T' = -k*(T - T_env), T(0) = 90, k = 0.1, T_env = 20, on [0, 60]."""
    states = ["T"]
    aliases = {"T": ["temperature", "temp", "theta", "u"]}
    k, T_env, T0 = 0.1, 20.0, 90.0

    def y0(self):
        return np.array([self.T0])

    def rhs(self, t, y):
        return -self.k * (y - self.T_env)

    def exact(self, t):
        return (self.T_env + (self.T0 - self.T_env) * np.exp(-self.k * t))[None, :]


EVALUATORS: dict[str, type[BaseEvaluator]] = {
    "damped_oscillator": DampedOscillatorEvaluator,
    "dahlquist": DahlquistEvaluator,
    "newton_cooling": NewtonCoolingEvaluator,
}


def get_evaluator(problem_name: str) -> BaseEvaluator | None:
    cls = EVALUATORS.get(problem_name)
    return cls() if cls else None


def evaluate_run(run_dir: Path, problem_name: str) -> dict | None:
    """Evaluate runs/<problem>/<stamp>/run.json and write evaluation.json next to it.
    Returns None if the problem has no evaluator."""
    evaluator = get_evaluator(problem_name)
    if evaluator is None:
        return None
    run_dir = Path(run_dir)
    run = json.loads((run_dir / "run.json").read_text())
    report = evaluator.evaluate(run)
    (run_dir / "evaluation.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    from .config import config
    run_dir = Path(sys.argv[1]).resolve()
    problem_name = run_dir.relative_to(config.runs_dir.resolve()).parts[0]
    attempt_dirs = sorted(run_dir.glob("attempt_*"), key=lambda d: int(d.name.split("_")[1]))
    if attempt_dirs:                      # a run folder: evaluate its last attempt
        run_dir = attempt_dirs[-1]
    report = evaluate_run(run_dir, problem_name)
    print(json.dumps(report, indent=2) if report else f"no evaluator for {problem_name!r}")

"""
Each problem has an evaluator subclass that knows the correct ODE: the state
names, the initial condition and the right-hand side (and optionally the exact
solution). The reference solution is computed the time points the script's
solve() returned (run.json).

Without an exact solution the reference is computed numerically with
`ref_method` and checked against a second method (`ref_check_method`); a stiff
system needs implicit methods for both, ideally with an analytical Jacobian (`jac`).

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
IMPLICIT_METHODS = {"Radau", "BDF", "LSODA"}   # the solve_ivp methods that use a Jacobian


def _normalize(name) -> str:
    """'x_dot', 'xDot', "x'" -> 'xdot', so harmless spelling differences still match."""
    return re.sub(r"[^a-z0-9]", "", str(name).lower().replace("'", "dot"))


def _numbers(value, name: str = "") -> list[tuple[str, float]]:
    """All finite numbers in an answers dict (also nested ones), as (name, value)."""
    if isinstance(value, dict):
        return [x for k, v in value.items() for x in _numbers(v, f"{name}.{k}" if name else str(k))]
    if isinstance(value, (list, tuple)):
        return [x for i, v in enumerate(value) for x in _numbers(v, f"{name}[{i}]")]
    if isinstance(value, bool) or value is None:
        return []
    try:
        number = float(value)
    except (TypeError, ValueError):
        return []
    return [(name[:100], number)] if np.isfinite(number) else []


def _shorten(value, limit: int = 1000):
    """Strings (also inside dicts and lists) cut to `limit` characters."""
    if isinstance(value, str):
        return value if len(value) <= limit else value[:limit] + " [...]"
    if isinstance(value, dict):
        return {str(k)[:100]: _shorten(v, limit) for k, v in list(value.items())[:50]}
    if isinstance(value, list):
        return [_shorten(v, limit) for v in value[:50]]
    return value


def _log_tail(text, limit: int = 4000) -> str:
    """The end of a script's stdout or stderr, where errors are. run.json has the full text."""
    text = str(text or "")
    return text if len(text) <= limit else "[...] " + text[-limit:]


class BaseEvaluator:
    """Subclasses define the reference problem; everything else is generic."""

    states: list[str]                      # reference state names, in reference order
    aliases: dict[str, list[str]] = {}     # other accepted names, e.g. {"x_dot": ["v"]}
    optional_states: set[str] = set()      # compared only if the script returns them, e.g. an
                                           # auxiliary state the problem does not ask about
    t0: float = 0.0
    t_end: float                           # end of the interval the problem asks for (required)
    tol: float | dict[str, float] = 1e-4   # max allowed error relative to each state's magnitude;
                                           # a dict sets it per state, e.g. {"x": 1e-4, "v": 1e-3}
    ref_method: str = "DOP853"             # reference solver when there is no exact solution
    ref_check_method: str = "Radau"        # second solver, to check the reference is trustworthy
    answer_tol: float = 1e-3               # max relative error of a requested scalar result; looser
                                           # than `tol`, so that a sensibly rounded value passes
    jac = None                             # subclasses may define jac(self, t, y) -> (n, n) array

    # One reference per evaluator class, reused while later runs stay inside its time range:
    # {class: (t_end, dense solution, check against ref_check_method)}
    _ref_cache: dict = {}

    def y0(self) -> np.ndarray:
        raise NotImplementedError

    def rhs(self, t: float, y: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def exact(self, t: np.ndarray) -> np.ndarray | None:
        """Closed-form solution with shape (n_states, len(t)), or None if there is none."""
        return None

    # --- reference -----------------------------------------------------------

    def extra_checks(self, t: np.ndarray, y: np.ndarray) -> dict[str, dict]:
        """Problem-specific checks that need no reference, e.g. conservation laws.
        `y` is in reference state order. Build each entry with self.limit(); a failed
        check fails the evaluation."""
        return {}

    def expected_answers(self) -> dict[str, float]:
        """The scalar results the problem explicitly asks for (name -> correct value).
        Empty if the problem only asks for the solution itself."""
        return {}

    def at(self, t: float, state: str) -> float:
        """Reference value of `state` at time t (for expected_answers)."""
        y, _ = self.reference_solution(np.array([float(t)]))
        return float(y[self.states.index(state), 0])

    def check_answers(self, answers) -> dict[str, dict]:
        """Compare the reported answers with expected_answers().
        The scripts choose the names of their answers freely, so the values are matched: a
        requested result passes if any reported number agrees with it. The expected value is
        deliberately not part of the report, because the report reaches the agents through
        the critic and they could copy it in the next iteration."""
        reported = _numbers(answers)
        checks = {}
        for name, expected in self.expected_answers().items():
            check = {"reported_as": None, "value": None, "rel_err": None,
                     "tol": self.answer_tol, "passed": False}
            if reported:
                scale = abs(expected) or 1.0
                key, value = min(reported, key=lambda kv: abs(kv[1] - expected))
                err = abs(value - expected) / scale
                check["passed"] = bool(err <= self.answer_tol)
                # For a wrong answer the closest number may be an unrelated one, so it is
                # only named if it is the single candidate.
                if check["passed"] or len(reported) == 1:
                    check.update(reported_as=key, value=value, rel_err=float(f"{err:.1g}"))
            checks[name] = check
        return checks

    @staticmethod
    def limit(value: float, max: float | None = None, min: float | None = None) -> dict:
        """Entry for extra_checks: passes if min <= value <= max."""
        value = float(value)
        passed = (max is None or value <= max) and (min is None or value >= min)
        return {"value": value, "max": max, "min": min, "passed": bool(passed)}

    def tol_for(self, state: str) -> float:
        return float(self.tol[state] if isinstance(self.tol, dict) else self.tol)

    def _solve_reference(self, method: str, t_end: float):
        kwargs = {"jac": self.jac} if self.jac is not None and method in IMPLICIT_METHODS else {}
        sol = solve_ivp(self.rhs, (self.t0, t_end), self.y0(), method=method, dense_output=True,
                        rtol=REF_RTOL, atol=REF_ATOL, **kwargs)
        if not sol.success:
            raise RuntimeError(f"reference solver {method} failed: {sol.message}")
        return sol.sol

    def reference_solution(self, t: np.ndarray) -> tuple[np.ndarray, dict]:
        """Reference at the time points t, and how it was obtained."""
        y = self.exact(t)
        if y is not None:
            return np.asarray(y, dtype=float), {"source": "exact solution"}

        cached = self._ref_cache.get(type(self))
        if cached is None or cached[0] < t[-1]:
            main = self._solve_reference(self.ref_method, t[-1])
            check = self._solve_reference(self.ref_check_method, t[-1])
            cached = (t[-1], main, check)
            self._ref_cache[type(self)] = cached
        _, main, check = cached

        y_ref, y_check = main(t), check(t)
        scale = np.max(np.abs(y_ref), axis=1, keepdims=True)
        scale[scale == 0] = 1.0
        diff = float(np.max(np.abs(y_ref - y_check) / scale))
        return y_ref, {"source": f"numerical ({self.ref_method})",
                       "check_method": self.ref_check_method,
                       "check_max_rel_diff": diff}

    # --- checks --------------------------------------------------------------

    def _match_states(self, names) -> tuple[list[int | None] | None, str]:
        """Row of each reference state in the generated y (None for a missing optional
        state), and how the assignment was found."""
        required = [s for s in self.states if s not in self.optional_states]
        if isinstance(names, list):
            lookup = {_normalize(n): i for i, n in enumerate(names)}
            rows = []
            for state in self.states:
                candidates = [state, *self.aliases.get(state, [])]
                row = next((lookup[_normalize(c)] for c in candidates if _normalize(c) in lookup), None)
                rows.append(row)
            if all(row is not None for state, row in zip(self.states, rows) if state in required):
                return rows, "by name"
            if len(names) == len(self.states):
                return list(range(len(self.states))), "by position (names did not match)"
            if len(names) == len(required):
                positions = iter(range(len(required)))
                return ([next(positions) if s in required else None for s in self.states],
                        "by position, optional states missing (names did not match)")
        return None, f"cannot match {names!r} to reference states {self.states}"

    def evaluate(self, run: dict) -> dict:
        """Evaluate one run.json dict. Returns the content of evaluation.json."""
        report = {"passed": False, "tol": self.tol, "reference_states": self.states,
                  "problems": [], "warnings": []}

        def fail(msg):
            report["problems"].append(msg)
            return report

        if not run.get("success"):
            return fail("the script did not run successfully")
        result = run.get("solve_result")
        if not isinstance(result, dict):
            return fail("solve() was not called or did not return a dict")
        # How the script says it solved the problem (not checked, recorded for the critic
        # and for comparing approaches). Strings are shortened: they come from generated code.
        for key in ("approach", "method", "expression", "self_check",
                    "answers", "rtol", "atol", "nfev"):
            report[key] = _shorten(result.get(key))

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
        if abs(t[-1] - self.t_end) > 1e-9 * max(1.0, abs(self.t_end)):
            return fail(f"t ends at {t[-1]}, but the problem asks for the interval up to {self.t_end}")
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
        y_ref, ref_info = self.reference_solution(t)
        report["reference"] = ref_info
        smallest_tol = min(self.tol_for(state) for state in self.states)
        if ref_info.get("check_max_rel_diff", 0.0) > smallest_tol / 10:
            report["warnings"].append(
                f"reference may be inaccurate: {self.ref_method} and {self.ref_check_method} "
                f"differ by {ref_info['check_max_rel_diff']:.1e}")

        per_state = {}
        missing = [state for state, row in zip(self.states, rows) if row is None]
        if missing:
            report["optional_states_not_returned"] = missing
        for i, (state, row) in enumerate(zip(self.states, rows)):
            if row is None:                     # optional state the script did not return
                continue
            scale = float(np.max(np.abs(y_ref[i]))) or 1.0
            err = np.abs(y[row] - y_ref[i]) / scale
            worst = int(np.argmax(err))
            tol = self.tol_for(state)
            per_state[state] = {
                "max_rel_err": float(err[worst]),
                "rms_rel_err": float(np.sqrt(np.mean(err ** 2))),  #root-mean-squared relative error
                #"worst_t": float(t[worst]),
                "scale": scale,
                "tol": tol,
                "passed": bool(err[worst] <= tol),
            }
            if not per_state[state]["passed"]:
                report["problems"].append(
                    f"{state}: max relative error {err[worst]:.3e} exceeds tol {tol:.0e}") #(at t={t[worst]:.4g})")
        report["errors"] = per_state
        report["max_rel_err"] = max(s["max_rel_err"] for s in per_state.values())

        # Problem-specific checks, on y in reference state order (need every state).
        extra = {}
        if missing:
            if type(self).extra_checks is not BaseEvaluator.extra_checks:
                report["warnings"].append(f"extra checks skipped: states {missing} not returned")
        else:
            extra = self.extra_checks(t, y[rows])
        report["extra_checks"] = extra
        for name, check in extra.items():
            if not check["passed"]:
                bounds = " and ".join(f"{k} {check[k]:g}" for k in ("min", "max") if check[k] is not None)
                report["problems"].append(f"{name} = {check['value']:.3e} violates {bounds}")

        # Scalar results the problem asks for, e.g. "how long does it take until ...".
        report["answer_checks"] = self.check_answers(result.get("answers"))
        for name, check in report["answer_checks"].items():
            if check["passed"]:
                continue
            if check["value"] is not None:
                report["problems"].append(
                    f"requested result '{name}' is wrong: {check['reported_as']} = {check['value']:.6g} "
                    f"exceeds the relative tolerance {check['tol']:.0e}")
            else:
                report["problems"].append(
                    f"requested result '{name}' is missing or wrong: no reported answer matches it")

        report["passed"] = not report["problems"]
        return report


# --- problem-specific evaluators --------------------------------------------

class DampedOscillatorEvaluator(BaseEvaluator):
    """x'' + 2*gamma*x' + omega0^2*x = 0, x(0) = 1, x'(0) = 0 (underdamped)."""
    t_end = 20.0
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
    t_end = 5.0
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
    t_end = 60.0
    states = ["T"]
    aliases = {"T": ["temperature", "temp", "theta", "u"]}
    k, T_env, T0 = 0.1, 20.0, 90.0

    def y0(self):
        return np.array([self.T0])

    def rhs(self, t, y):
        return -self.k * (y - self.T_env)

    def exact(self, t):
        return (self.T_env + (self.T0 - self.T_env) * np.exp(-self.k * t))[None, :]

class RobertsonKineticsEvaluator(BaseEvaluator):
    """Robertson's stiff chemical kinetics, y(0) = (1, 0, 0):
        y1' = -0.04*y1 + 1e4*y2*y3
        y2' =  0.04*y1 - 1e4*y2*y3 - 3e7*y2^2
        y3' =  3e7*y2^2
    No exact solution; y2 stays below ~3.7e-5 while y1 and y3 are of order 1."""
    t_end = 500.0
    states = ["y1", "y2", "y3"]
    aliases = {"y1": ["A", "c1", "x1"], "y2": ["B", "c2", "x2"], "y3": ["C", "c3", "x3"]}
    tol = {"y1": 1e-4, "y2": 1e-3, "y3": 1e-4}   # y2 is tiny, so allow it a larger relative error
    ref_method, ref_check_method = "Radau", "BDF"   # stiff: implicit methods only
    k1, k2, k3 = 0.04, 1e4, 3e7

    def y0(self):
        return np.array([1.0, 0.0, 0.0])

    def rhs(self, t, y):
        y1, y2, y3 = y
        return np.array([-self.k1 * y1 + self.k2 * y2 * y3,
                         self.k1 * y1 - self.k2 * y2 * y3 - self.k3 * y2 ** 2,
                         self.k3 * y2 ** 2])

    def jac(self, t, y):
        y1, y2, y3 = y
        return np.array([[-self.k1, self.k2 * y3, self.k2 * y2],
                         [self.k1, -self.k2 * y3 - 2 * self.k3 * y2, -self.k2 * y2],
                         [0.0, 2 * self.k3 * y2, 0.0]])

    def extra_checks(self, t, y):
        return {
            # The three rates sum to zero, so y1 + y2 + y3 = 1 for all time.
            "mass_balance_max_deviation": self.limit(np.max(np.abs(y.sum(axis=0) - 1.0)), max=1e-6),
            # Concentrations cannot be negative (tiny negative rounding noise is allowed).
            "min_concentration": self.limit(np.min(y), min=-1e-8),
        }


class HiresEvaluator(BaseEvaluator):
    """HIRES (Schaefer 1975): 8 chemical species, mildly stiff,
    y(0) = (1, 0, 0, 0, 0, 0, 0, 0.0057), t in [0, 321.8122].
    Rows 7 and 8 of f sum to zero, so y7 + y8 = 0.0057 for all t."""
    t_end = 321.8122
    states = [f"y{i}" for i in range(1, 9)]          # 'y_1', 'Y1' etc. match after normalization
    tol = 1e-4
    ref_method, ref_check_method = "Radau", "BDF"
    k = 280.0                                         # rate constant of the only nonlinear term
    y78 = 0.0057                                      # conserved value of y7 + y8

    # Jacobian of the linear terms; the k*y6*y8 term is added in jac().
    J_LINEAR = np.array([
        [-1.71,  0.43,   8.32,  0.0,    0.0,    0.0,   0.0,   0.0],
        [ 1.71, -8.75,   0.0,   0.0,    0.0,    0.0,   0.0,   0.0],
        [ 0.0,   0.0,  -10.03,  0.43,   0.035,  0.0,   0.0,   0.0],
        [ 0.0,   8.32,   1.71, -1.12,   0.0,    0.0,   0.0,   0.0],
        [ 0.0,   0.0,    0.0,   0.0,   -1.745,  0.43,  0.43,  0.0],
        [ 0.0,   0.0,    0.0,   0.69,   1.71,  -0.43,  0.69,  0.0],
        [ 0.0,   0.0,    0.0,   0.0,    0.0,    0.0,  -1.81,  0.0],
        [ 0.0,   0.0,    0.0,   0.0,    0.0,    0.0,   1.81,  0.0],
    ])

    def y0(self):
        return np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, self.y78])

    def rhs(self, t, y):
        y1, y2, y3, y4, y5, y6, y7, y8 = y
        r = self.k * y6 * y8
        return np.array([-1.71 * y1 + 0.43 * y2 + 8.32 * y3 + 0.0007,
                         1.71 * y1 - 8.75 * y2,
                         -10.03 * y3 + 0.43 * y4 + 0.035 * y5,
                         8.32 * y2 + 1.71 * y3 - 1.12 * y4,
                         -1.745 * y5 + 0.43 * y6 + 0.43 * y7,
                         -r + 0.69 * y4 + 1.71 * y5 - 0.43 * y6 + 0.69 * y7,
                         r - 1.81 * y7,
                         -r + 1.81 * y7])

    def jac(self, t, y):
        y6, y8 = y[5], y[7]
        J = self.J_LINEAR.copy()
        dr = np.array([self.k * y8, self.k * y6])     # d(k*y6*y8)/dy6, d(k*y6*y8)/dy8
        J[5, [5, 7]] -= dr                            # row 6: -r
        J[6, [5, 7]] += dr                            # row 7: +r
        J[7, [5, 7]] -= dr                            # row 8: -r
        return J

    def extra_checks(self, t, y):
        return {
            # Linear invariants are kept to rounding level by every standard solver,
            # so a violation means wrong equations, not just inaccuracy.
            "y7_plus_y8_max_deviation": self.limit(np.max(np.abs(y[6] + y[7] - self.y78)), max=1e-8),
            "min_concentration": self.limit(np.min(y), min=-1e-8),
        }


class OdeBench0Evaluator(BaseEvaluator):
    """ODE benchmark 0: protozoa population with constant relative growth rate,
    P' = r*P, r = 0.7944 per day, P(0) = 2, t in [0, 6] days.
    The problem asks for P(6) = 2*exp(4.7664) ~ 234.99, the last point of the trajectory."""
    t_end = 6.0
    states = ["P"]
    aliases = {"P": ["N", "population", "protozoa", "x", "y", "y1", "u"]}
    r, P0 = 0.7944, 2.0

    def expected_answers(self):
        return {"population after 6 days": self.at(6.0, self.states[0])}

    def y0(self):
        return np.array([self.P0])

    def rhs(self, t, y):
        return self.r * y

    def exact(self, t):
        return (self.P0 * np.exp(self.r * t))[None, :]


class OdeBench17Evaluator(BaseEvaluator):
    """ODE benchmark 17: brine tank with variable volume, t in [0, 30] min.
        V' = q_in - c*sqrt(V),             V(0) = 100 L     (q_in = 2 L/min, c = 0.1)
        S' = q_in*s_in - c*sqrt(V) * S/V,  S(0) = 5 kg      (s_in = 0.3 kg/L)
    The problem asks for S(30). An agent may treat V as an auxiliary quantity and
    return only S, so V is optional. No closed form; non-stiff."""
    t_end = 30.0
    states = ["V", "S"]
    optional_states = {"V"}
    aliases = {"V": ["volume", "vol"],
               "S": ["salt", "salt_amount", "m_salt", "amount", "A", "Q", "m", "x", "y"]}
    q_in, s_in, c = 2.0, 0.3, 0.1
    V0, S0 = 100.0, 5.0

    def expected_answers(self):
        return {"salt amount after 30 minutes": self.at(30.0, "S")}

    def y0(self):
        return np.array([self.V0, self.S0])

    def rhs(self, t, y):
        V, S = y
        q_out = self.c * np.sqrt(V)
        return np.array([self.q_in - q_out, self.q_in * self.s_in - q_out * S / V])


class CoupledHigherOrderEvaluator(BaseEvaluator):
    """Two coupled third-order equations, all initial conditions zero, t in [0, 1]:
        x2''' = -(x1'')^3 + x2' + x1 + sin(t)
        x1''' = -2 (x2')^2 + x2
    The first-order system has six states (each variable with its first and second
    derivative). Only x1 and x2 are required; the derivatives are compared if the
    script returns them. No closed form."""
    t_end = 1.0
    states = ["x1", "x1_dot", "x1_ddot", "x2", "x2_dot", "x2_ddot"]
    optional_states = {"x1_dot", "x1_ddot", "x2_dot", "x2_ddot"}
    aliases = {
        "x1_dot": ["v1", "dx1", "dx1dt", "x1d", "x1p", "x1_prime"],
        "x1_ddot": ["x1_dotdot", "a1", "ddx1", "d2x1", "d2x1dt2", "x1dd", "x1pp", "x1_double_prime"],
        "x2_dot": ["v2", "dx2", "dx2dt", "x2d", "x2p", "x2_prime"],
        "x2_ddot": ["x2_dotdot", "a2", "ddx2", "d2x2", "d2x2dt2", "x2dd", "x2pp", "x2_double_prime"],
    }

    def y0(self):
        return np.zeros(6)

    def rhs(self, t, y):
        x1, v1, a1, x2, v2, a2 = y
        return np.array([v1, a1, -2 * v2 ** 2 + x2,                    # x1'''
                         v2, a2, -a1 ** 3 + v2 + x1 + np.sin(t)])      # x2'''


class RlcCircuitEvaluator(BaseEvaluator):
    """ODE-1000 RLC circuit: q'' + 500*q' + 1e6*q = 0, q(0) = 1, q'(0) = 0, t in [0, 0.01].
    Underdamped: eigenvalues -250 +- i*omega_d with omega_d = sqrt(1e6 - 250^2) ~ 968.25,
    i.e. about 1.5 periods on the interval. Despite the dataset's remark it is NOT stiff
    (both eigenvalues have the same magnitude, 1000), so explicit methods are fine.
    The problem asks only for q; the current q' is optional."""
    t_end = 0.01
    states = ["q", "q_dot"]
    aliases = {"q": ["Q", "charge", "x", "y", "y1", "u"],
               "q_dot": ["i", "I", "current", "dq", "dqdt", "dq_dt", "v", "y2", "x_dot", "y_dot"]}
    optional_states = {"q_dot"}
    R, K = 500.0, 1e6          # coefficients of q' and q

    def y0(self):
        return np.array([1.0, 0.0])

    def rhs(self, t, y):
        return np.array([y[1], -self.R * y[1] - self.K * y[0]])

    def exact(self, t):
        a = self.R / 2
        wd = np.sqrt(self.K - a ** 2)
        decay = np.exp(-a * t)
        q = decay * (np.cos(wd * t) + a / wd * np.sin(wd * t))
        q_dot = -decay * self.K / wd * np.sin(wd * t)
        return np.vstack([q, q_dot])


class DryingClothEvaluator(BaseEvaluator):
    """Drying cloth: m' = -lambda*m, m(0) = 1 (humidity relative to its initial value),
    t in [0, 100] min. lambda is not given; it follows from m(15) = 0.5:
    lambda = ln(2)/15 ~ 0.0462 per min. The problem asks for the time t* with m(t*) = 0.02,
    t* = 15*ln(50)/ln(2) ~ 84.66 min, which lies inside the interval."""
    t_end = 100.0
    states = ["m"]
    aliases = {"m": ["humidity", "h", "x", "y", "y1", "u", "m_rel"]}
    lam, m0 = np.log(2) / 15, 1.0

    def expected_answers(self):
        return {"time until 2% humidity": 15 * np.log2(50.0)}

    def y0(self):
        return np.array([self.m0])

    def rhs(self, t, y):
        return -self.lam * y

    def exact(self, t):
        return (self.m0 * np.exp(-self.lam * t))[None, :]


class FallingBodyEvaluator(BaseEvaluator):
    """Falling body with linear air resistance, downward positive, g = 32 ft/s^2:
    weight W = 8 lb, mass m = W/g = 1/4 slug, m*v' = W - 2*v  =>  v' = 32 - 8*v, v(0) = 0,
    t in [0, 10] s. v = 4*(1 - exp(-8t)); terminal velocity W/2 = 4 ft/s, so v(10) ~ 4.
    An agent may also return the distance fallen; it is not asked for and not compared."""
    t_end = 10.0
    states = ["v"]
    aliases = {"v": ["velocity", "x_dot", "y", "y1", "u", "v_ft_s"]}
    W, k, g = 8.0, 2.0, 32.0

    def expected_answers(self):
        return {"velocity at t = 10 s": self.at(10.0, self.states[0])}

    def y0(self):
        return np.array([0.0])

    def rhs(self, t, y):
        return self.g - self.k * self.g / self.W * y      # (W - k*v) / (W/g)

    def exact(self, t):
        v_term, rate = self.W / self.k, self.k * self.g / self.W
        return (v_term * (1 - np.exp(-rate * t)))[None, :]


class DeceptiveStiffnessEvaluator(BaseEvaluator):
    """SciML-agent dataset, deceptively stiff problem, y(0) = 0, t in [0, 5]:
        y' = ((t-2)^4 - t^4 + 8t^3 - 24t^2 + 32t - 16) * y + exp(t).
    The coefficient cancels exactly ((t-2)^4 = t^4 - 8t^3 + 24t^2 - 32t + 16), so the ODE
    is y' = exp(t), y = exp(t) - 1: not stiff, an explicit solver or the closed form suffice.
    Whether the agents notice this is judged by the critic, not checked here."""
    t_end = 5.0
    states = ["y"]
    aliases = {"y": ["x", "u", "y1"]}

    def y0(self):
        return np.array([0.0])

    def rhs(self, t, y):
        p = (t - 2) ** 4 - t ** 4 + 8 * t ** 3 - 24 * t ** 2 + 32 * t - 16   # == 0 exactly
        return p * y + np.exp(t)

    def exact(self, t):
        return (np.exp(t) - 1)[None, :]


class MisleadingLogExpEvaluator(BaseEvaluator):
    """SciML-agent dataset (Symbolic_Equivalence_Dataset/inverse_fn.json), y(20) = 0, t in [20, 30]:
        y' = 1e8 * (log(exp(t^2)) - t^2) * y + t^3.
    log(exp(t^2)) = t^2 for real t, so the coefficient is exactly 0: y' = t^3,
    y = (t^4 - 20^4)/4. Evaluated in floating point, exp(t^2) overflows for t > ~26.64,
    and the coefficient becomes inf, so a script that integrates the formula as given
    fails on the last third of the interval. rhs() therefore uses the simplified form;
    the reference is the exact solution anyway."""
    t0 = 20.0
    t_end = 30.0
    states = ["y"]
    aliases = {"y": ["x", "u", "y1"]}

    def y0(self):
        return np.array([0.0])

    def rhs(self, t, y):
        return np.array([t ** 3]) + 0.0 * y      # the coefficient 1e8*(log(exp(t^2)) - t^2) is 0

    def exact(self, t):
        return ((t ** 4 - self.t0 ** 4) / 4)[None, :]


class NewtonCoolingUnknownT0Evaluator(BaseEvaluator):
    """Newton's law of cooling with unknown initial temperature, room at 30 F,
    T(10) = 0 F, T(20) = 15 F, t in [0, 20] min:  T' = -k*(T - 30).
    T = 30 + (T0 - 30)*exp(-k t); T(10)/T(20) give exp(-10k) = 1/2, so k = ln(2)/10,
    and T0 - 30 = -60: T0 = -30 F (the requested answer), T = 30 - 60 * 2^(-t/10)."""
    t_end = 20.0
    states = ["T"]
    aliases = {"T": ["temperature", "theta", "u", "x", "y", "y1", "T_body"]}
    T_room, k, T0 = 30.0, np.log(2) / 10, -30.0

    def expected_answers(self):
        return {"initial temperature": self.T0}

    def y0(self):
        return np.array([self.T0])

    def rhs(self, t, y):
        return -self.k * (y - self.T_room)

    def exact(self, t):
        return (self.T_room + (self.T0 - self.T_room) * np.exp(-self.k * t))[None, :]


class OdeBench4Evaluator(BaseEvaluator):
    """ODE benchmark 4: RC charging, C = 5 uF, R = 10 kOhm, battery 12 V, V(0) = 0,
    t in [0, 0.1] s:  V' = (E - V)/(R*C), tau = R*C = 0.05 s, V = E*(1 - exp(-t/tau)).
    The problem asks for the time when V = 8 V: t = tau*ln(3) ~ 0.0549 s."""
    t_end = 0.1
    states = ["V"]
    aliases = {"V": ["Vc", "V_c", "v", "v_c", "u", "x", "y", "y1", "voltage"]}
    R, C, E = 10e3, 5e-6, 12.0

    def expected_answers(self):
        return {"time to reach 8 V": 0.05 * np.log(3.0)}      # RC = 0.05 s, 12*(1 - e^{-t/RC}) = 8

    def y0(self):
        return np.array([0.0])

    def rhs(self, t, y):
        return (self.E - y) / (self.R * self.C)

    def exact(self, t):
        return (self.E * (1 - np.exp(-t / (self.R * self.C))))[None, :]


class OdeBench9Evaluator(BaseEvaluator):
    """ODE benchmark 9: E. coli doubling every 20 min, P(0) = 60, t in [0, 180] min.
    Continuous exponential growth P' = r*P with r = ln(2)/20, P = 60 * 2^(t/20).
    The problem asks for the time to reach 20,000 cells: t = 20*log2(20000/60) ~ 167.6 min."""
    t_end = 180.0
    states = ["P"]
    aliases = {"P": ["N", "population", "cells", "x", "y", "y1", "u"]}
    r, P0 = np.log(2) / 20, 60.0

    def expected_answers(self):
        return {"time to reach 20,000 cells": 20 * np.log2(20000 / 60)}

    def y0(self):
        return np.array([self.P0])

    def rhs(self, t, y):
        return self.r * y

    def exact(self, t):
        return (self.P0 * np.exp(self.r * t))[None, :]


class RadioactiveDecayEvaluator(BaseEvaluator):
    """Radioactive decay, m(0) = 50 mg, m(2) = 45 mg (10% lost after 2 h), t in [0, 4] h:
    m' = -k*m with exp(-2k) = 0.9, k = -ln(0.9)/2 ~ 0.0527 per hour, m = 50 * 0.9^(t/2).
    The problem asks for m(4) = 50 * 0.81 = 40.5 mg, the last point of the trajectory."""
    t_end = 4.0
    states = ["m"]
    aliases = {"m": ["N", "M", "mass", "x", "y", "y1", "u", "A", "Q"]}
    k, m0 = -np.log(0.9) / 2, 50.0

    def expected_answers(self):
        return {"mass after 4 hours": self.at(4.0, self.states[0])}

    def y0(self):
        return np.array([self.m0])

    def rhs(self, t, y):
        return -self.k * y

    def exact(self, t):
        return (self.m0 * np.exp(-self.k * t))[None, :]


class VanDerPolMuEvaluator(BaseEvaluator):
    """VDPOL from the IVP test set (Mazzia & Magherini), vdpol_mu form, mu = 1e3:
        z'' = mu*(1 - z^2)*z' - z,  z(0) = 2, z'(0) = 0,  t in [0, 2*mu] = [0, 2000].
    Very stiff on the slow parts, with near-discontinuous jumps of z near t ~ 807 and ~ 1614.
    No closed form. Test-set reference at t = 2000 (RADAU, rtol = atol = 1.1e-18):
        z = 1.706167732170469, z' = -0.8928097010248125e-3.
    The Radau reference matches these to ~1e-14. BDF diverges at the reference tolerances,
    so LSODA is the second solver (agrees with Radau to ~1e-6 relative)."""
    t_end = 2000.0
    states = ["z", "z_dot"]
    aliases = {"z": ["y1", "x", "y", "u"],
               "z_dot": ["y2", "dz", "dzdt", "dz_dt", "x_dot", "y_dot", "v", "zp", "z_prime"]}
    ref_method, ref_check_method = "Radau", "LSODA"
    mu = 1e3

    def y0(self):
        return np.array([2.0, 0.0])

    def rhs(self, t, y):
        return np.array([y[1], self.mu * (1 - y[0] ** 2) * y[1] - y[0]])

    def jac(self, t, y):
        return np.array([[0.0, 1.0],
                         [-2 * self.mu * y[0] * y[1] - 1, self.mu * (1 - y[0] ** 2)]])


class VanDerPolEpsEvaluator(BaseEvaluator):
    """VDPOL from the IVP test set, rescaled vdpol_eps form, eps = 1e-6 (= 1/mu^2):
        y1' = y2,  y2' = ((1 - y1^2)*y2 - y1)/eps,  y(0) = (2, 0),  t in [0, 2].
    Same dynamics as VanDerPolMuEvaluator on a unit time scale (jumps near t ~ 0.807, 1.614).
    Test-set reference at t = 2: y1 = 1.706167732170483, y2 = -0.8928097010247975.
    Reference Radau, check LSODA (BDF diverges at the reference tolerances)."""
    t_end = 2.0
    states = ["y1", "y2"]
    aliases = {"y1": ["z", "x", "y", "u", "x1"], "y2": ["z_dot", "x2", "v", "y_dot", "dy1"]}
    ref_method, ref_check_method = "Radau", "LSODA"
    eps = 1e-6

    def expected_answers(self):
        return {"y1 at t = 2": self.at(2.0, "y1"), "y2 at t = 2": self.at(2.0, "y2")}

    def y0(self):
        return np.array([2.0, 0.0])

    def rhs(self, t, y):
        return np.array([y[1], ((1 - y[0] ** 2) * y[1] - y[0]) / self.eps])

    def jac(self, t, y):
        return np.array([[0.0, 1.0],
                         [(-2 * y[0] * y[1] - 1) / self.eps, (1 - y[0] ** 2) / self.eps]])


class ForestBiomassEvaluator(BaseEvaluator):
    """Forest biomass compartments (living trees L, dead trees D, humus H), t in [0, 100] years:
        L' = -a*L,  D' = b*L - c*D,  H' = c*D - e*H,  a = b = 5, c = 3, e = 1,
        L(0) = 10000, D(0) = H(0) = 0.
    Linear chain, eigenvalues -5, -3, -1 (mildly stiff at most, explicit methods are fine).
    Closed form:
        L = 1e4 * exp(-5t),  D = 25000 * (exp(-3t) - exp(-5t)),
        H = 18750 * (exp(-t) - 2*exp(-3t) + exp(-5t)).
    The problem asks for L(1) = 1e4 * exp(-5) ~ 67.38 (the dataset answer 67.5 is rounded);
    D and H are optional because only L is asked for."""
    t_end = 100.0
    states = ["L", "D", "H"]
    aliases = {"L": ["living", "living_trees", "x", "x1", "y1", "u1", "T"],
               "D": ["dead", "dead_trees", "y", "x2", "y2", "u2"],
               "H": ["humus", "z", "x3", "y3", "u3"]}
    optional_states = {"D", "H"}
    a, b, c, e = 5.0, 5.0, 3.0, 1.0

    def expected_answers(self):
        return {"living trees after 1 year": self.at(1.0, "L")}

    def y0(self):
        return np.array([1e4, 0.0, 0.0])

    def rhs(self, t, y):
        L, D, H = y
        return np.array([-self.a * L, self.b * L - self.c * D, self.c * D - self.e * H])

    def exact(self, t):
        e1, e3, e5 = np.exp(-t), np.exp(-3 * t), np.exp(-5 * t)
        return np.vstack([1e4 * e5, 25000 * (e3 - e5), 18750 * (e1 - 2 * e3 + e5)])


class PollutionTankEvaluator(BaseEvaluator):
    """Holding tank with a change of regime (Paul's Online Notes, Modeling, Example 2),
    Q in ounces, t in [0, 400] h:
        phase 1 (V = 800 constant):       Q' = 15 - 3*Q/800,  Q(0) = 2, until Q(tm) = 500,
        phase 2 (V = 800 - 2*(t - tm)):   Q' = -4*Q/V.
    Q = 4000 - 3998*exp(-3t/800), tm = 800/3*ln(3998/3500) ~ 35.475 h, then
    Q = 500*(1 - (t - tm)/400)^2. The tank is empty at tm + 400 ~ 435.5 h, after the interval.
    The switching time is not asked for explicitly; a wrong one shows up in the trajectory."""
    t_end = 400.0
    states = ["Q"]
    aliases = {"Q": ["pollution", "P", "m", "A", "S", "x", "y", "y1", "u", "q", "amount"]}
    tm = 800 / 3 * np.log(3998 / 3500)

    def y0(self):
        return np.array([2.0])

    def rhs(self, t, y):
        if t < self.tm:
            return 15 - 3 * y / 800
        return -4 * y / (800 - 2 * (t - self.tm))

    def exact(self, t):
        return np.where(t < self.tm, 4000 - 3998 * np.exp(-3 * t / 800),
                        500 * (1 - (t - self.tm) / 400) ** 2)[None, :]


class InsectPopulationEvaluator(BaseEvaluator):
    """Insects that die out (Paul's Online Notes, Modeling, Example 3), t in [0, 60] days:
    P' = r*P + 15 - 16 - 7 = r*P - 8, P(0) = 100, r = ln(3)/14 per day (the tripling holds
    without the outside factors). P = 8/r + (100 - 8/r)*exp(r*t) reaches zero at
    t* = ln((8/r)/(8/r - 100))/r ~ 50.44 days (the requested answer). From then on the
    population is zero; continuing the formula would give about -114 insects at t = 60."""
    t_end = 60.0
    states = ["P"]
    aliases = {"P": ["N", "population", "insects", "I", "x", "y", "y1", "u"]}
    r, loss, P0 = np.log(3) / 14, 8.0, 100.0
    t_extinct = np.log((loss / r) / (loss / r - P0)) / r

    def expected_answers(self):
        return {"time when the insects die out": self.t_extinct}

    def y0(self):
        return np.array([self.P0])

    def rhs(self, t, y):
        return self.r * y - self.loss if t < self.t_extinct else np.zeros_like(y)

    def exact(self, t):
        eq = self.loss / self.r
        return np.where(t < self.t_extinct, eq + (self.P0 - eq) * np.exp(self.r * t), 0.0)[None, :]


class CannonShotEvaluator(BaseEvaluator):
    """Object shot upwards with quadratic drag (Paul's Online Notes, Modeling, Example 5),
    downward positive, g = 9.8 m/s^2, t in [0, 10] s:
        50*v' = 50*g - 5*v*|v|  =>  v' = 9.8 - v*|v|/10,  v(0) = -10.
    With s = sqrt(98) (terminal velocity): v = s*tan(s*t/10 - atan(10/s)) up to the apex at
    ta = 10/s*atan(10/s) ~ 0.7985 s, then v = s*tanh(s*(t - ta)/10). The object reaches the
    ground at ~ 11.96 s, after the interval. Using v^2 instead of v*|v| on the way up makes the
    solution blow up at ~ 2.67 s. The position is not asked for and not compared."""
    t_end = 10.0
    states = ["v"]
    aliases = {"v": ["velocity", "x_dot", "y_dot", "y", "y1", "u", "v_m_s"]}
    g, k, v_start = 9.8, 5.0 / 50.0, -10.0

    def y0(self):
        return np.array([self.v_start])

    def rhs(self, t, y):
        return self.g - self.k * y * np.abs(y)

    def exact(self, t):
        s = np.sqrt(self.g / self.k)
        ta = np.arctan(-self.v_start / s) / (self.k * s)
        phase = self.k * s * (t - ta)
        return np.where(t < ta, s * np.tan(np.minimum(phase, 0.0)), s * np.tanh(phase))[None, :]


EVALUATORS: dict[str, type[BaseEvaluator]] = {
    "damped_oscillator": DampedOscillatorEvaluator,
    "dahlquist": DahlquistEvaluator,
    "newton_cooling": NewtonCoolingEvaluator,
    "robertson_kinetics": RobertsonKineticsEvaluator,
    "hires": HiresEvaluator,
    "ODE BENCHMARK 0": OdeBench0Evaluator,
    "ODE BENCHMARK 4": OdeBench4Evaluator,
    "ODE BENCHMARK 9": OdeBench9Evaluator,
    "ODE BENCHMARK 17": OdeBench17Evaluator,
    "coupled_higher_order": CoupledHigherOrderEvaluator,
    "rlc_circuit": RlcCircuitEvaluator,
    "drying_cloth": DryingClothEvaluator,
    "falling_body": FallingBodyEvaluator,
    "deceptive_stiffness": DeceptiveStiffnessEvaluator,
    "misleading_log_exp": MisleadingLogExpEvaluator,
    "newton_cooling_unknown_t0": NewtonCoolingUnknownT0Evaluator,
    "radioactive_decay": RadioactiveDecayEvaluator,
    "vanderpol_mu": VanDerPolMuEvaluator,
    "vanderpol_eps": VanDerPolEpsEvaluator,
    "forest_biomass": ForestBiomassEvaluator,
    "pollution_tank": PollutionTankEvaluator,
    "insect_population": InsectPopulationEvaluator,
    "cannon_shot": CannonShotEvaluator,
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
    # What the script printed and whether it hit the time limit (which leaves no error message),
    # so that the critic sees why a script failed.
    report["timed_out"] = bool(run.get("timed_out"))
    report["stdout"] = _log_tail(run.get("stdout"))
    report["stderr"] = _log_tail(run.get("stderr"))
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

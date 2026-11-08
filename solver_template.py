# The script must define:
import numpy as np

def rhs(t: float, y: np.ndarray) -> np.ndarray:
    """Right-hand side f(t, y) of the first-order system y' = f(t, y)."""

def solve(t_eval: np.ndarray) -> dict:
    """Solve the problem. Must return a dict with:
       "t":           the time points (must equal t_eval)
       "y":           array of shape (n_states, len(t_eval))
       "states":      list of n_states names, one per row of "y", in the same order;
                      use the symbols from the problem statement, e.g. ["x", "x_dot"]
       "answers":     dict of named scalar results the problem asks for,
                      e.g. {"t_reach_40": 20.12}
       "method":      name of the integrator used, e.g. "RK45", "Radau"
       "rtol", "atol": tolerances used
       "nfev":        number of RHS evaluations (from the solver result)
       "assumptions": list of strings, empty if none
    """

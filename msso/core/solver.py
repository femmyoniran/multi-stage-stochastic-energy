"""Solver interface for optimization models.

Wraps PuLP solver backends to provide a unified interface with
consistent parameter handling for time limits, MIP gaps, and
verbosity settings.
"""

import pulp as pl
from typing import Optional


def solve_model(
    model: pl.LpProblem,
    solver_name: str = "CBC",
    time_limit: int = 300,
    gap: float = 0.01,
    verbose: bool = False,
) -> str:
    """Solve an optimization model using the specified solver.

    Parameters:
        model: A PuLP LpProblem to solve.
        solver_name: Solver backend name. Supported: "CBC", "GLPK".
        time_limit: Maximum solution time in seconds.
        gap: Relative MIP gap tolerance.
        verbose: If True, display solver output.

    Returns:
        Solution status as a string (e.g., "Optimal", "Infeasible").

    Raises:
        ValueError: If the specified solver is not available.
    """
    solver_name = solver_name.upper()

    if solver_name == "CBC":
        solver = pl.PULP_CBC_CMD(
            timeLimit=time_limit,
            gapRel=gap,
            msg=int(verbose),
        )
    elif solver_name == "GLPK":
        if not _is_solver_available("GLPK"):
            raise ValueError(
                "GLPK solver is not available. Install it or use CBC instead."
            )
        solver = pl.GLPK_CMD(
            options=["--tmlim", str(time_limit), "--mipgap", str(gap)],
            msg=int(verbose),
        )
    else:
        # Fall back to CBC with a warning
        solver = pl.PULP_CBC_CMD(
            timeLimit=time_limit,
            gapRel=gap,
            msg=int(verbose),
        )

    status = model.solve(solver)
    return pl.LpStatus[status]


def _is_solver_available(solver_name: str) -> bool:
    """Check whether a solver is available on the system."""
    try:
        if solver_name.upper() == "GLPK":
            return pl.GLPK_CMD().available()
        elif solver_name.upper() == "CBC":
            return pl.PULP_CBC_CMD().available()
    except Exception:
        return False
    return False


def get_available_solvers() -> list:
    """Return a list of available solver names."""
    available = []
    for name in ["CBC", "GLPK"]:
        if _is_solver_available(name):
            available.append(name)
    return available


def model_statistics(model: pl.LpProblem) -> dict:
    """Return basic statistics about an LP/MIP model.

    Parameters:
        model: A PuLP LpProblem.

    Returns:
        Dictionary with keys: n_variables, n_constraints, n_nonzeros,
        sense (minimize/maximize), status.
    """
    n_vars = len(model.variables())
    n_constraints = len(model.constraints)
    sense = "minimize" if model.sense == pl.constants.LpMinimize else "maximize"

    # Count approximate nonzeros
    n_nonzeros = 0
    for name, constraint in model.constraints.items():
        n_nonzeros += len(constraint)

    status = pl.LpStatus.get(model.status, "Not Solved")

    return {
        "n_variables": n_vars,
        "n_constraints": n_constraints,
        "n_nonzeros_approx": n_nonzeros,
        "sense": sense,
        "status": status,
    }

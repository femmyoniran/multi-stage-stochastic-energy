"""Conditional Value at Risk (CVaR) computation and constraint generation.

Implements CVaR as a coherent risk measure following the Rockafellar-Uryasev
formulation. CVaR at confidence level alpha measures the expected loss in the
worst (1 - alpha) fraction of scenarios, providing a tractable, convex
risk measure suitable for linear and mixed-integer programming.

References:
    Rockafellar, R.T. and Uryasev, S. (2000). Optimization of Conditional
    Value-at-Risk. Journal of Risk, 2(3), 21-42.
"""

import numpy as np
from typing import Optional, Union


def compute_var(
    losses: np.ndarray,
    alpha: float = 0.95,
    probabilities: Optional[np.ndarray] = None,
) -> float:
    """Compute Value at Risk (VaR) at confidence level alpha.

    VaR_alpha is the smallest value v such that the probability of
    losses exceeding v is at most (1 - alpha).

    Parameters:
        losses: Array of loss values (one per scenario).
        alpha: Confidence level in (0, 1). Higher alpha means a more
            conservative (higher quantile) risk measure.
        probabilities: Optional scenario probabilities. If None,
            equal probabilities are assumed.

    Returns:
        VaR value (scalar).
    """
    _validate_alpha(alpha)
    losses = np.asarray(losses, dtype=float)

    if probabilities is None:
        return float(np.percentile(losses, alpha * 100))

    probabilities = np.asarray(probabilities, dtype=float)
    _validate_probabilities(probabilities, len(losses))

    # Sort by loss value and compute weighted quantile
    sorted_idx = np.argsort(losses)
    sorted_losses = losses[sorted_idx]
    sorted_probs = probabilities[sorted_idx]
    cum_probs = np.cumsum(sorted_probs)

    # VaR is the first loss where cumulative probability >= alpha
    idx = np.searchsorted(cum_probs, alpha, side="left")
    idx = min(idx, len(sorted_losses) - 1)
    return float(sorted_losses[idx])


def compute_cvar(
    losses: np.ndarray,
    alpha: float = 0.95,
    probabilities: Optional[np.ndarray] = None,
) -> float:
    """Compute Conditional Value at Risk (CVaR) at confidence level alpha.

    CVaR_alpha is the expected loss in the worst (1 - alpha) fraction of
    scenarios. It is a coherent risk measure satisfying sub-additivity,
    positive homogeneity, monotonicity, and translation invariance.

    For discrete distributions, CVaR is computed as:
        CVaR_alpha = min_{eta} { eta + 1/(1-alpha) * E[max(loss - eta, 0)] }

    Parameters:
        losses: Array of loss values (one per scenario).
        alpha: Confidence level in (0, 1).
        probabilities: Optional scenario probabilities. If None,
            equal probabilities are assumed.

    Returns:
        CVaR value (scalar).
    """
    _validate_alpha(alpha)
    losses = np.asarray(losses, dtype=float)

    if probabilities is None:
        probabilities = np.ones(len(losses)) / len(losses)
    else:
        probabilities = np.asarray(probabilities, dtype=float)
    _validate_probabilities(probabilities, len(losses))

    var = compute_var(losses, alpha, probabilities)

    # CVaR = VaR + E[max(loss - VaR, 0)] / (1 - alpha)
    excess = np.maximum(losses - var, 0.0)
    cvar = var + np.dot(probabilities, excess) / (1.0 - alpha)
    return float(cvar)


def compute_mean_cvar(
    losses: np.ndarray,
    alpha: float = 0.95,
    risk_aversion: float = 0.5,
    probabilities: Optional[np.ndarray] = None,
) -> float:
    """Compute the mean-CVaR objective value.

    The mean-CVaR objective combines the expected loss with CVaR:
        J = (1 - lambda) * E[loss] + lambda * CVaR_alpha[loss]

    where lambda is the risk aversion parameter.

    Parameters:
        losses: Array of loss values (one per scenario).
        alpha: CVaR confidence level.
        risk_aversion: Weight on CVaR term (lambda in [0, 1]).
        probabilities: Optional scenario probabilities.

    Returns:
        Mean-CVaR objective value (scalar).
    """
    if not 0.0 <= risk_aversion <= 1.0:
        raise ValueError(f"risk_aversion must be in [0, 1], got {risk_aversion}.")

    losses = np.asarray(losses, dtype=float)
    if probabilities is None:
        probabilities = np.ones(len(losses)) / len(losses)
    else:
        probabilities = np.asarray(probabilities, dtype=float)

    expected = float(np.dot(probabilities, losses))
    cvar = compute_cvar(losses, alpha, probabilities)
    return (1.0 - risk_aversion) * expected + risk_aversion * cvar


def cvar_decomposition(
    losses: np.ndarray,
    alpha: float = 0.95,
    probabilities: Optional[np.ndarray] = None,
) -> dict:
    """Compute a detailed CVaR decomposition.

    Returns VaR, CVaR, expected shortfall, tail probability, and
    the scenarios contributing to the tail.

    Parameters:
        losses: Array of loss values.
        alpha: CVaR confidence level.
        probabilities: Optional scenario probabilities.

    Returns:
        Dictionary with keys: var, cvar, expected_loss, tail_scenarios,
        tail_expected_loss, excess_over_var.
    """
    losses = np.asarray(losses, dtype=float)
    if probabilities is None:
        probabilities = np.ones(len(losses)) / len(losses)
    else:
        probabilities = np.asarray(probabilities, dtype=float)

    var = compute_var(losses, alpha, probabilities)
    cvar = compute_cvar(losses, alpha, probabilities)
    expected = float(np.dot(probabilities, losses))

    tail_mask = losses >= var
    tail_scenarios = np.where(tail_mask)[0].tolist()
    tail_weight = float(np.sum(probabilities[tail_mask]))
    if tail_weight > 0:
        tail_expected = float(np.dot(probabilities[tail_mask], losses[tail_mask]) / tail_weight)
    else:
        tail_expected = var

    return {
        "var": var,
        "cvar": cvar,
        "expected_loss": expected,
        "tail_scenarios": tail_scenarios,
        "tail_expected_loss": tail_expected,
        "tail_probability": tail_weight,
        "excess_over_var": float(cvar - var),
    }


def _validate_alpha(alpha: float) -> None:
    """Check that alpha is a valid confidence level."""
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}.")


def _validate_probabilities(probs: np.ndarray, expected_len: int) -> None:
    """Check that probabilities are valid."""
    if len(probs) != expected_len:
        raise ValueError(
            f"Probability array length ({len(probs)}) does not match "
            f"loss array length ({expected_len})."
        )
    if np.any(probs < 0):
        raise ValueError("Probabilities must be non-negative.")
    total = np.sum(probs)
    if not np.isclose(total, 1.0, atol=1e-6):
        raise ValueError(f"Probabilities must sum to 1, got {total}.")

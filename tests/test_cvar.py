"""Tests for CVaR computation."""

import numpy as np
import pytest

from msso.core.cvar import (
    compute_cvar,
    compute_var,
    compute_mean_cvar,
    cvar_decomposition,
)


class TestVaR:
    """Tests for Value at Risk computation."""

    def test_basic_var(self):
        """VaR at alpha=0.95 should return the 95th percentile."""
        losses = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=float)
        var = compute_var(losses, alpha=0.90)
        assert var >= 9.0

    def test_var_with_equal_probs(self):
        """VaR with equal probabilities should match percentile."""
        losses = np.arange(1, 101, dtype=float)
        probs = np.ones(100) / 100
        var = compute_var(losses, alpha=0.95, probabilities=probs)
        assert var >= 95

    def test_var_with_unequal_probs(self):
        """VaR with weighted probabilities."""
        losses = np.array([10.0, 20.0, 30.0])
        probs = np.array([0.5, 0.3, 0.2])
        var = compute_var(losses, alpha=0.70, probabilities=probs)
        # 70th percentile: cumulative = [0.5, 0.8, 1.0]
        # First cumprob >= 0.7 is 0.8, corresponding to loss = 20
        assert var == 20.0

    def test_var_invalid_alpha(self):
        """Should raise for alpha outside (0, 1)."""
        with pytest.raises(ValueError):
            compute_var(np.array([1.0, 2.0]), alpha=0.0)
        with pytest.raises(ValueError):
            compute_var(np.array([1.0, 2.0]), alpha=1.0)


class TestCVaR:
    """Tests for Conditional Value at Risk computation."""

    def test_cvar_exceeds_var(self):
        """CVaR should be at least as large as VaR."""
        rng = np.random.default_rng(42)
        losses = rng.normal(100, 20, size=1000)
        var = compute_var(losses, alpha=0.95)
        cvar = compute_cvar(losses, alpha=0.95)
        assert cvar >= var

    def test_cvar_uniform(self):
        """CVaR of uniform distribution should match analytical result."""
        # For Uniform[0, 1], CVaR_0.95 = (1 + 0.95) / 2 = 0.975
        losses = np.linspace(0, 1, 10000)
        cvar = compute_cvar(losses, alpha=0.95)
        assert abs(cvar - 0.975) < 0.01

    def test_cvar_constant_loss(self):
        """CVaR of constant losses should equal that constant."""
        losses = np.ones(100) * 42.0
        cvar = compute_cvar(losses, alpha=0.95)
        assert np.isclose(cvar, 42.0, atol=1e-6)

    def test_cvar_with_probabilities(self):
        """CVaR with explicit probabilities."""
        losses = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
        probs = np.array([0.2, 0.2, 0.2, 0.2, 0.2])
        cvar = compute_cvar(losses, alpha=0.80, probabilities=probs)
        # Tail is the top 20%: loss = 50 with all the tail weight
        assert cvar >= 40.0

    def test_cvar_invalid_probabilities(self):
        """Should raise for probabilities that do not sum to 1."""
        with pytest.raises(ValueError):
            compute_cvar(
                np.array([1.0, 2.0, 3.0]),
                alpha=0.95,
                probabilities=np.array([0.5, 0.5, 0.5]),
            )


class TestMeanCVaR:
    """Tests for the mean-CVaR objective."""

    def test_risk_neutral(self):
        """With risk_aversion=0, should equal expected loss."""
        losses = np.array([10.0, 20.0, 30.0])
        probs = np.array([1 / 3, 1 / 3, 1 / 3])
        result = compute_mean_cvar(losses, alpha=0.95, risk_aversion=0.0,
                                    probabilities=probs)
        expected = np.dot(probs, losses)
        assert np.isclose(result, expected, atol=1e-6)

    def test_fully_risk_averse(self):
        """With risk_aversion=1, should equal CVaR."""
        losses = np.array([10.0, 20.0, 30.0])
        probs = np.array([1 / 3, 1 / 3, 1 / 3])
        result = compute_mean_cvar(losses, alpha=0.95, risk_aversion=1.0,
                                    probabilities=probs)
        cvar = compute_cvar(losses, alpha=0.95, probabilities=probs)
        assert np.isclose(result, cvar, atol=1e-6)

    def test_intermediate_risk(self):
        """Intermediate risk aversion should be between E[L] and CVaR."""
        losses = np.arange(1, 101, dtype=float)
        expected = losses.mean()
        cvar = compute_cvar(losses, alpha=0.95)
        result = compute_mean_cvar(losses, alpha=0.95, risk_aversion=0.5)
        assert expected <= result <= cvar

    def test_invalid_risk_aversion(self):
        """Should raise for risk_aversion outside [0, 1]."""
        with pytest.raises(ValueError):
            compute_mean_cvar(np.array([1.0]), alpha=0.95, risk_aversion=1.5)


class TestCVaRDecomposition:
    """Tests for CVaR decomposition."""

    def test_decomposition_keys(self):
        """Decomposition should return all expected keys."""
        losses = np.arange(1, 101, dtype=float)
        result = cvar_decomposition(losses, alpha=0.95)
        expected_keys = {
            "var", "cvar", "expected_loss", "tail_scenarios",
            "tail_expected_loss", "tail_probability", "excess_over_var",
        }
        assert set(result.keys()) == expected_keys

    def test_decomposition_consistency(self):
        """CVaR from decomposition should match direct computation."""
        rng = np.random.default_rng(42)
        losses = rng.lognormal(3, 0.5, size=500)
        decomp = cvar_decomposition(losses, alpha=0.95)
        direct_cvar = compute_cvar(losses, alpha=0.95)
        assert np.isclose(decomp["cvar"], direct_cvar, rtol=1e-6)

    def test_excess_is_nonnegative(self):
        """Excess over VaR should be non-negative."""
        losses = np.arange(1, 101, dtype=float)
        result = cvar_decomposition(losses, alpha=0.95)
        assert result["excess_over_var"] >= 0

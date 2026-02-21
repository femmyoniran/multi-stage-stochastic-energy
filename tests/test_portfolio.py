"""Tests for the portfolio optimization interface."""

import numpy as np
import pytest

from msso.models.energy_assets import SolarPV, OnshoreWind, NaturalGasCCGT, BatteryStorage
from msso.models.portfolio import PortfolioOptimizer, OptimizationResult


class TestPortfolioOptimizer:
    """Tests for the PortfolioOptimizer class."""

    def _make_optimizer(self):
        assets = [
            SolarPV(capacity_factor=0.25),
            NaturalGasCCGT(),
        ]
        return PortfolioOptimizer(
            assets=assets,
            planning_horizon=10,
            stage_duration=5,
            discount_rate=0.05,
        )

    def test_basic_optimization(self):
        """Optimizer should return an optimal result."""
        opt = self._make_optimizer()
        result = opt.optimize(
            base_demand=10_000_000,
            budget_per_stage=5e9,
            rps_targets=[0.1, 0.2],
            risk_aversion=0.5,
            cvar_alpha=0.95,
            n_branches=2,
            seed=42,
        )
        assert result.status == "Optimal"
        assert result.objective > 0
        assert not result.investment_plan.empty

    def test_result_summary(self):
        """Result summary should be a non-empty string."""
        opt = self._make_optimizer()
        result = opt.optimize(
            base_demand=10_000_000,
            budget_per_stage=5e9,
            n_branches=2,
            seed=42,
        )
        summary = result.summary()
        assert isinstance(summary, str)
        assert "Optimal" in summary
        assert "Expected Cost" in summary

    def test_scenario_costs_array(self):
        """Scenario costs should have one entry per scenario."""
        opt = self._make_optimizer()
        result = opt.optimize(
            base_demand=10_000_000,
            budget_per_stage=5e9,
            n_branches=3,
            seed=42,
        )
        # n_stages=2, branching=3 => 3 scenarios
        assert len(result.scenario_costs) == 3
        assert all(c > 0 for c in result.scenario_costs)

    def test_risk_neutral(self):
        """Risk-neutral optimization (lambda=0) should succeed."""
        opt = self._make_optimizer()
        result = opt.optimize(
            base_demand=10_000_000,
            budget_per_stage=5e9,
            risk_aversion=0.0,
            n_branches=2,
            seed=42,
        )
        assert result.status == "Optimal"

    def test_fully_risk_averse(self):
        """Fully risk-averse optimization (lambda=1) should succeed."""
        opt = self._make_optimizer()
        result = opt.optimize(
            base_demand=10_000_000,
            budget_per_stage=5e9,
            risk_aversion=1.0,
            n_branches=2,
            seed=42,
        )
        assert result.status == "Optimal"

    def test_multiple_assets(self):
        """Should work with a larger asset portfolio."""
        assets = [
            SolarPV(capacity_factor=0.25),
            OnshoreWind(capacity_factor=0.35),
            NaturalGasCCGT(),
            BatteryStorage(),
        ]
        opt = PortfolioOptimizer(
            assets=assets,
            planning_horizon=10,
            stage_duration=5,
        )
        result = opt.optimize(
            base_demand=20_000_000,
            budget_per_stage=8e9,
            rps_targets=[0.2, 0.3],
            n_branches=2,
            seed=42,
        )
        assert result.status == "Optimal"
        assert len(result.investment_plan.index) == 4

    def test_invalid_horizon(self):
        """Should reject horizons that produce fewer than 2 stages."""
        with pytest.raises(ValueError):
            PortfolioOptimizer(
                assets=[SolarPV()],
                planning_horizon=4,
                stage_duration=5,
            )

    def test_investment_plan_columns(self):
        """Investment plan should have one column per stage."""
        opt = self._make_optimizer()
        result = opt.optimize(
            base_demand=10_000_000,
            budget_per_stage=5e9,
            n_branches=2,
            seed=42,
        )
        assert len(result.investment_plan.columns) == 2  # 2 stages

    def test_efficient_frontier(self):
        """Efficient frontier should return a DataFrame with correct shape."""
        opt = self._make_optimizer()
        frontier = opt.compute_efficient_frontier(
            base_demand=10_000_000,
            n_points=3,
            budget_per_stage=5e9,
            n_branches=2,
            seed=42,
        )
        assert len(frontier) == 3
        assert "risk_aversion" in frontier.columns
        assert "expected_cost" in frontier.columns
        assert "cvar" in frontier.columns

    def test_model_stats(self):
        """Result should include model statistics."""
        opt = self._make_optimizer()
        result = opt.optimize(
            base_demand=10_000_000,
            budget_per_stage=5e9,
            n_branches=2,
            seed=42,
        )
        assert "n_variables" in result.model_stats
        assert "n_constraints" in result.model_stats
        assert result.model_stats["n_variables"] > 0

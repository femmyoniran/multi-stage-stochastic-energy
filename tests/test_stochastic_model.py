"""Tests for the multi-stage stochastic optimization model."""

import numpy as np
import pytest

from msso.core.scenario_tree import ScenarioTree, ScenarioGenerator
from msso.core.stochastic_model import MultiStageStochasticModel
from msso.models.energy_assets import SolarPV, OnshoreWind, NaturalGasCCGT, BatteryStorage


def _build_small_model():
    """Helper to build a small test model."""
    assets = [SolarPV(capacity_factor=0.25), NaturalGasCCGT()]

    tree = ScenarioTree(n_stages=2, branching=2)
    tree.build(seed=42)

    gen = ScenarioGenerator(seed=42)
    node_params = gen.generate_energy_scenario_data(
        tree=tree,
        assets=assets,
        base_demand=10_000_000,
        stage_duration=5,
    )

    global_params = {
        "risk_aversion": 0.3,
        "cvar_alpha": 0.95,
        "discount_rate": 0.05,
        "stage_duration": 5,
        "budget_per_stage": 5e9,
        "rps_targets": {0: 0.10, 1: 0.20},
        "initial_capacity": {"solar_pv": 0, "natural_gas_ccgt": 0},
    }

    model = MultiStageStochasticModel(
        scenario_tree=tree,
        assets=assets,
        node_params=node_params,
        global_params=global_params,
    )
    return model, tree


class TestMultiStageStochasticModel:
    """Tests for the MultiStageStochasticModel class."""

    def test_build_creates_model(self):
        """build() should create a PuLP model."""
        model, tree = _build_small_model()
        lp = model.build()
        assert lp is not None
        assert len(lp.variables()) > 0
        assert len(lp.constraints) > 0

    def test_solve_returns_optimal(self):
        """Model should solve to optimality."""
        model, tree = _build_small_model()
        model.build()
        status = model.solve(time_limit=60)
        assert status == "Optimal"

    def test_solution_structure(self):
        """Solution should contain expected keys."""
        model, tree = _build_small_model()
        model.build()
        model.solve(time_limit=60)
        solution = model.get_solution()

        assert solution is not None
        assert "status" in solution
        assert "objective" in solution
        assert "investments" in solution
        assert "generation" in solution
        assert "capacity" in solution
        assert "scenario_costs" in solution
        assert "var" in solution
        assert "cvar" in solution

    def test_demand_is_met(self):
        """Generation should meet demand at every node."""
        model, tree = _build_small_model()
        model.build()
        model.solve(time_limit=60)
        solution = model.get_solution()

        assert solution is not None
        gen = solution["generation"]
        asset_names = [a.name for a in model.assets]

        for node_id in tree.nodes:
            demand = model.node_params[node_id].get("demand", 0)
            total_gen = sum(gen.get((a, node_id), 0) for a in asset_names)
            # Allow small numerical tolerance (within 1 MWh)
            assert total_gen >= demand - 1.0, (
                f"Node {node_id}: generation {total_gen:.0f} < demand {demand:.0f}"
            )

    def test_nonnegative_investments(self):
        """All investment values should be non-negative."""
        model, tree = _build_small_model()
        model.build()
        model.solve(time_limit=60)
        solution = model.get_solution()

        assert solution is not None
        for key, val in solution["investments"].items():
            assert val >= -1e-6, f"Negative investment at {key}: {val}"

    def test_capacity_evolution(self):
        """Cumulative capacity should equal initial + sum of investments."""
        model, tree = _build_small_model()
        model.build()
        model.solve(time_limit=60)
        solution = model.get_solution()

        assert solution is not None
        invest = solution["investments"]
        cap = solution["capacity"]

        for a_name in [a.name for a in model.assets]:
            for node_id, node in tree.nodes.items():
                path = tree.get_ancestor_path(node_id)
                expected_cap = sum(invest.get((a_name, nid), 0) for nid in path)
                actual_cap = cap.get((a_name, node_id), 0)
                assert abs(expected_cap - actual_cap) < 1e-3, (
                    f"Capacity mismatch for {a_name} at node {node_id}: "
                    f"expected {expected_cap:.1f}, got {actual_cap:.1f}"
                )

    def test_cvar_exceeds_expected_cost(self):
        """CVaR should be at least as large as expected cost."""
        model, tree = _build_small_model()
        model.build()
        model.solve(time_limit=60)
        solution = model.get_solution()

        assert solution is not None
        probs = tree.get_scenario_probabilities()
        costs = np.array([
            solution["scenario_costs"][s] for s in sorted(solution["scenario_costs"])
        ])
        expected = np.dot(probs, costs)
        # CVaR >= E[cost] in general (for alpha > 0.5 with non-degenerate dist)
        assert solution["cvar"] >= expected - 1e-3

    def test_investment_summary(self):
        """Investment summary should have entries for all assets and stages."""
        model, tree = _build_small_model()
        model.build()
        model.solve(time_limit=60)

        summary = model.get_investment_summary()
        assert "solar_pv" in summary
        assert "natural_gas_ccgt" in summary
        assert 0 in summary["solar_pv"]
        assert 1 in summary["solar_pv"]

    def test_risk_neutral_vs_risk_averse(self):
        """Risk-averse solution should have lower CVaR than risk-neutral."""
        assets = [SolarPV(capacity_factor=0.25), NaturalGasCCGT()]
        tree = ScenarioTree(n_stages=2, branching=3)
        tree.build(seed=42)

        gen = ScenarioGenerator(seed=42)
        node_params = gen.generate_energy_scenario_data(
            tree=tree, assets=assets, base_demand=10_000_000, stage_duration=5,
        )

        base_params = {
            "cvar_alpha": 0.95,
            "discount_rate": 0.05,
            "stage_duration": 5,
            "budget_per_stage": 5e9,
            "rps_targets": {},
            "initial_capacity": {"solar_pv": 0, "natural_gas_ccgt": 0},
        }

        # Risk-neutral
        params_neutral = {**base_params, "risk_aversion": 0.0}
        model_neutral = MultiStageStochasticModel(tree, assets, node_params, params_neutral)
        model_neutral.build()
        model_neutral.solve(time_limit=60)
        sol_neutral = model_neutral.get_solution()

        # Risk-averse
        params_averse = {**base_params, "risk_aversion": 1.0}
        model_averse = MultiStageStochasticModel(tree, assets, node_params, params_averse)
        model_averse.build()
        model_averse.solve(time_limit=60)
        sol_averse = model_averse.get_solution()

        assert sol_neutral is not None
        assert sol_averse is not None
        # Risk-averse CVaR should be <= risk-neutral CVaR (or very close)
        assert sol_averse["cvar"] <= sol_neutral["cvar"] + 1e-3

"""Tests for scenario tree construction and manipulation."""

import numpy as np
import pytest

from msso.core.scenario_tree import ScenarioTree, ScenarioNode, ScenarioGenerator


class TestScenarioTree:
    """Tests for the ScenarioTree class."""

    def test_basic_construction(self):
        """Tree with uniform branching should have correct node counts."""
        tree = ScenarioTree(n_stages=3, branching=2)
        tree.build(seed=42)

        assert tree.n_stages == 3
        assert tree.n_nodes == 7  # 1 + 2 + 4
        assert tree.n_scenarios == 4

    def test_branching_list(self):
        """Tree with variable branching should respect per-stage branches."""
        tree = ScenarioTree(n_stages=3, branching=[2, 3])
        tree.build(seed=42)

        assert len(tree.get_nodes_at_stage(0)) == 1
        assert len(tree.get_nodes_at_stage(1)) == 2
        assert len(tree.get_nodes_at_stage(2)) == 6
        assert tree.n_scenarios == 6

    def test_probabilities_sum_to_one(self):
        """Leaf node probabilities must sum to 1."""
        tree = ScenarioTree(n_stages=4, branching=3)
        tree.build(seed=42)

        probs = tree.get_scenario_probabilities()
        assert np.isclose(probs.sum(), 1.0, atol=1e-10)

    def test_equal_probabilities(self):
        """With uniform branching, all leaf probabilities should be equal."""
        tree = ScenarioTree(n_stages=3, branching=3)
        tree.build(seed=42)

        probs = tree.get_scenario_probabilities()
        assert np.allclose(probs, 1.0 / 9.0)

    def test_root_node(self):
        """Root node should have stage 0 and no parent."""
        tree = ScenarioTree(n_stages=3, branching=2)
        tree.build(seed=42)

        root = tree.root
        assert root.stage == 0
        assert root.parent_id is None
        assert root.probability == 1.0

    def test_ancestor_path(self):
        """Ancestor path should start at root and end at the given node."""
        tree = ScenarioTree(n_stages=3, branching=2)
        tree.build(seed=42)

        leaf = tree.get_leaf_nodes()[0]
        path = tree.get_ancestor_path(leaf.node_id)
        assert path[0] == 0  # root
        assert path[-1] == leaf.node_id
        assert len(path) == 3

    def test_scenarios_are_complete_paths(self):
        """Each scenario should be a path from root to a leaf."""
        tree = ScenarioTree(n_stages=4, branching=2)
        tree.build(seed=42)

        scenarios = tree.get_scenarios()
        for path in scenarios:
            assert path[0] == 0
            assert tree.nodes[path[-1]].children_ids == []
            assert len(path) == 4

    def test_data_generators(self):
        """Nodes should contain data when generators are provided."""
        def const_gen(stage, parent_data, rng, n_branches):
            return [float(stage)] * n_branches

        tree = ScenarioTree(n_stages=3, branching=2)
        tree.build(data_generators={"test_param": const_gen}, seed=42)

        root = tree.root
        assert "test_param" in root.data
        assert root.data["test_param"] == 0.0

        stage1_nodes = tree.get_nodes_at_stage(1)
        for node in stage1_nodes:
            assert node.data["test_param"] == 1.0

    def test_invalid_stages(self):
        """Should reject n_stages < 2."""
        with pytest.raises(ValueError):
            ScenarioTree(n_stages=1, branching=2)

    def test_invalid_branching_length(self):
        """Should reject mismatched branching list length."""
        with pytest.raises(ValueError):
            ScenarioTree(n_stages=3, branching=[2, 3, 4])

    def test_subtree_leaves(self):
        """Subtree leaves should be correct."""
        tree = ScenarioTree(n_stages=3, branching=2)
        tree.build(seed=42)

        root_leaves = tree.get_subtree_leaves(0)
        assert len(root_leaves) == 4

        # A stage-1 node should have 2 leaves
        stage1_node = tree.get_nodes_at_stage(1)[0]
        sub_leaves = tree.get_subtree_leaves(stage1_node.node_id)
        assert len(sub_leaves) == 2

    def test_summary(self):
        """Summary should contain key information."""
        tree = ScenarioTree(n_stages=3, branching=3)
        tree.build(seed=42)

        summary = tree.summary()
        assert "Stages" in summary
        assert "3" in summary
        assert "9" in summary  # number of scenarios

    def test_assign_node_data(self):
        """Should be able to assign data to nodes after construction."""
        tree = ScenarioTree(n_stages=2, branching=2)
        tree.build(seed=42)

        tree.assign_node_data(0, {"demand": 100.0})
        assert tree.root.data["demand"] == 100.0


class TestScenarioGenerator:
    """Tests for the ScenarioGenerator class."""

    def test_demand_generator(self):
        """Demand generator should produce positive values."""
        gen = ScenarioGenerator(seed=42)
        demand_fn = gen.demand_generator(base_demand=50e6)

        values = demand_fn(1, {"demand": 50e6}, None, 3)
        assert len(values) == 3
        assert all(v > 0 for v in values)

    def test_capacity_factor_generator(self):
        """Capacity factor generator should stay in [0, 1]."""
        gen = ScenarioGenerator(seed=42)
        cf_fn = gen.capacity_factor_generator(base_cf=0.25)

        for _ in range(10):
            values = cf_fn(1, {"capacity_factor": 0.25}, None, 3)
            assert all(0 <= v <= 1 for v in values)

    def test_cost_trajectory_generator(self):
        """Cost trajectory should generally decline for negative rate."""
        gen = ScenarioGenerator(seed=42)
        cost_fn = gen.cost_trajectory_generator(
            base_cost=1200, annual_decline_mean=-0.04
        )

        values = cost_fn(1, {"cost": 1200}, None, 3)
        assert len(values) == 3
        assert all(v > 0 for v in values)

    def test_fuel_price_generator(self):
        """Fuel prices should be positive."""
        gen = ScenarioGenerator(seed=42)
        fuel_fn = gen.fuel_price_generator(base_price=3.5)

        values = fuel_fn(1, {"fuel_price": 3.5}, None, 3)
        assert all(v > 0 for v in values)

    def test_generate_energy_scenario_data(self):
        """Should produce data for all nodes and assets."""
        from msso.models.energy_assets import SolarPV, NaturalGasCCGT

        tree = ScenarioTree(n_stages=3, branching=2)
        tree.build(seed=42)

        assets = [SolarPV(), NaturalGasCCGT()]
        gen = ScenarioGenerator(seed=42)
        data = gen.generate_energy_scenario_data(
            tree=tree,
            assets=assets,
            base_demand=50e6,
        )

        assert len(data) == tree.n_nodes
        for node_id in tree.nodes:
            assert node_id in data
            assert "demand" in data[node_id]
            assert "solar_pv" in data[node_id]
            assert "natural_gas_ccgt" in data[node_id]
            assert data[node_id]["solar_pv"]["capital_cost"] > 0

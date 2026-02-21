"""Scenario tree construction for multi-stage stochastic programming.

Provides classes for building, manipulating, and querying scenario trees
that represent the information structure in multi-stage stochastic
optimization models for energy infrastructure planning.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Union, Callable, Any
from copy import deepcopy


@dataclass
class ScenarioNode:
    """A single node in a scenario tree.

    Each node represents a state of the world at a particular decision stage,
    encoding the realized values of uncertain parameters up to that point.

    Attributes:
        node_id: Unique integer identifier.
        stage: Decision stage index (0-based).
        parent_id: Node ID of the parent, or None for the root.
        probability: Unconditional probability of reaching this node.
        data: Dictionary of realized uncertain parameter values.
        children_ids: List of child node IDs.
    """

    node_id: int
    stage: int
    parent_id: Optional[int]
    probability: float
    data: Dict[str, Any] = field(default_factory=dict)
    children_ids: List[int] = field(default_factory=list)


class ScenarioTree:
    """Multi-stage scenario tree for stochastic programming.

    The tree represents the branching structure of uncertainty over a
    finite planning horizon. Each root-to-leaf path defines one scenario
    with an associated probability weight. Non-anticipativity is enforced
    implicitly: variables indexed by tree nodes automatically share
    decisions across scenarios that are indistinguishable at a given stage.

    Parameters:
        n_stages: Number of decision stages (including stage 0).
        branching: Branching factor. Either a single integer applied
            uniformly, or a list of length (n_stages - 1) specifying
            the number of branches at each stage transition.
    """

    def __init__(self, n_stages: int, branching: Union[int, List[int]]):
        if n_stages < 2:
            raise ValueError("n_stages must be at least 2.")
        self.n_stages = n_stages
        if isinstance(branching, int):
            self.branching = [branching] * (n_stages - 1)
        else:
            if len(branching) != n_stages - 1:
                raise ValueError(
                    f"Branching list length ({len(branching)}) must equal "
                    f"n_stages - 1 ({n_stages - 1})."
                )
            self.branching = list(branching)

        self.nodes: Dict[int, ScenarioNode] = {}
        self._next_id: int = 0
        self._scenarios: Optional[List[List[int]]] = None
        self._built: bool = False

    def build(
        self,
        data_generators: Optional[Dict[str, Callable]] = None,
        seed: Optional[int] = None,
    ) -> "ScenarioTree":
        """Construct the tree structure and optionally populate node data.

        Parameters:
            data_generators: Dictionary mapping parameter names to callables
                with signature (stage, parent_data, rng, n_branches) -> list.
                Each callable returns a list of values with length n_branches.
            seed: Random seed for reproducibility.

        Returns:
            self, for method chaining.
        """
        self.nodes.clear()
        self._next_id = 0
        self._scenarios = None

        rng = np.random.default_rng(seed)

        # Create root node
        root_data = {}
        if data_generators:
            for name, gen_fn in data_generators.items():
                vals = gen_fn(0, {}, rng, 1)
                root_data[name] = vals[0] if isinstance(vals, (list, np.ndarray)) else vals

        root = ScenarioNode(
            node_id=self._get_next_id(),
            stage=0,
            parent_id=None,
            probability=1.0,
            data=root_data,
        )
        self.nodes[root.node_id] = root

        # Build level by level
        current_level = [root]
        for stage in range(1, self.n_stages):
            n_branches = self.branching[stage - 1]
            next_level = []

            for parent in current_level:
                # Generate data for branches
                branch_data_list = self._generate_branch_data(
                    data_generators, stage, parent.data, rng, n_branches
                )
                branch_prob = parent.probability / n_branches

                for b in range(n_branches):
                    child = ScenarioNode(
                        node_id=self._get_next_id(),
                        stage=stage,
                        parent_id=parent.node_id,
                        probability=branch_prob,
                        data=branch_data_list[b] if branch_data_list else {},
                    )
                    parent.children_ids.append(child.node_id)
                    self.nodes[child.node_id] = child
                    next_level.append(child)

            current_level = next_level

        self._built = True
        return self

    def _generate_branch_data(
        self,
        generators: Optional[Dict[str, Callable]],
        stage: int,
        parent_data: Dict,
        rng: np.random.Generator,
        n_branches: int,
    ) -> List[Dict]:
        """Generate data dictionaries for each branch from a parent node."""
        if not generators:
            return [{}] * n_branches

        param_arrays = {}
        for name, gen_fn in generators.items():
            vals = gen_fn(stage, parent_data, rng, n_branches)
            if not isinstance(vals, (list, np.ndarray)):
                vals = [vals] * n_branches
            if len(vals) < n_branches:
                vals = list(vals) + [vals[-1]] * (n_branches - len(vals))
            param_arrays[name] = vals

        result = []
        for b in range(n_branches):
            d = {}
            for name in generators:
                d[name] = param_arrays[name][b]
            result.append(d)
        return result

    def _get_next_id(self) -> int:
        nid = self._next_id
        self._next_id += 1
        return nid

    @property
    def root(self) -> ScenarioNode:
        """Return the root node of the tree."""
        return self.nodes[0]

    def get_node(self, node_id: int) -> ScenarioNode:
        """Return a node by its ID."""
        return self.nodes[node_id]

    def get_nodes_at_stage(self, stage: int) -> List[ScenarioNode]:
        """Return all nodes belonging to a given stage."""
        return [n for n in self.nodes.values() if n.stage == stage]

    def get_leaf_nodes(self) -> List[ScenarioNode]:
        """Return all leaf (terminal) nodes."""
        return self.get_nodes_at_stage(self.n_stages - 1)

    def get_ancestor_path(self, node_id: int) -> List[int]:
        """Return the sequence of node IDs from root to the given node."""
        path = []
        current = node_id
        while current is not None:
            path.append(current)
            current = self.nodes[current].parent_id
        return list(reversed(path))

    def get_scenarios(self) -> List[List[int]]:
        """Return all scenarios as root-to-leaf node ID paths."""
        if self._scenarios is not None:
            return self._scenarios
        leaves = self.get_leaf_nodes()
        self._scenarios = [self.get_ancestor_path(leaf.node_id) for leaf in leaves]
        return self._scenarios

    def get_scenario_probabilities(self) -> np.ndarray:
        """Return the probability of each scenario."""
        leaves = self.get_leaf_nodes()
        return np.array([leaf.probability for leaf in leaves])

    @property
    def n_scenarios(self) -> int:
        """Total number of scenarios (leaf nodes)."""
        return len(self.get_leaf_nodes())

    @property
    def n_nodes(self) -> int:
        """Total number of nodes in the tree."""
        return len(self.nodes)

    def get_children(self, node_id: int) -> List[ScenarioNode]:
        """Return child nodes of the specified node."""
        return [self.nodes[cid] for cid in self.nodes[node_id].children_ids]

    def get_subtree_leaves(self, node_id: int) -> List[ScenarioNode]:
        """Return all leaf nodes reachable from the given node."""
        node = self.nodes[node_id]
        if not node.children_ids:
            return [node]
        leaves = []
        for cid in node.children_ids:
            leaves.extend(self.get_subtree_leaves(cid))
        return leaves

    def get_scenarios_through_node(self, node_id: int) -> List[int]:
        """Return indices of scenarios that pass through the given node."""
        subtree_leaf_ids = {l.node_id for l in self.get_subtree_leaves(node_id)}
        all_leaves = self.get_leaf_nodes()
        return [i for i, leaf in enumerate(all_leaves) if leaf.node_id in subtree_leaf_ids]

    def assign_node_data(self, node_id: int, data: Dict[str, Any]) -> None:
        """Assign or update data for a specific node."""
        self.nodes[node_id].data.update(data)

    def summary(self) -> str:
        """Return a text summary of the tree structure."""
        lines = [
            "Scenario Tree",
            f"  Stages:          {self.n_stages}",
            f"  Branching:       {self.branching}",
            f"  Total nodes:     {self.n_nodes}",
            f"  Total scenarios: {self.n_scenarios}",
            f"  Nodes per stage: {[len(self.get_nodes_at_stage(t)) for t in range(self.n_stages)]}",
        ]
        probs = self.get_scenario_probabilities()
        lines.append(f"  Prob. range:     [{probs.min():.6f}, {probs.max():.6f}]")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (
            f"ScenarioTree(n_stages={self.n_stages}, branching={self.branching}, "
            f"nodes={self.n_nodes}, scenarios={self.n_scenarios})"
        )


class ScenarioGenerator:
    """Generates stochastic parameter realizations for energy planning.

    Provides factory methods that produce callable generators compatible
    with ScenarioTree.build(). Supports correlated sampling of demand,
    capacity factors, technology costs, and fuel prices.

    Parameters:
        seed: Random seed for reproducibility.
    """

    def __init__(self, seed: Optional[int] = None):
        self.rng = np.random.default_rng(seed)

    def demand_generator(
        self,
        base_demand: float,
        annual_growth_mean: float = 0.015,
        annual_growth_std: float = 0.008,
        stage_duration: int = 5,
    ) -> Callable:
        """Create a demand scenario generator.

        Models demand as a multiplicative random walk with normally
        distributed growth rates.

        Parameters:
            base_demand: Base annual demand in MWh.
            annual_growth_mean: Mean annual growth rate.
            annual_growth_std: Standard deviation of annual growth rate.
            stage_duration: Years per planning stage.

        Returns:
            Callable for use with ScenarioTree.build().
        """
        rng = self.rng

        def generator(stage, parent_data, _rng, n_branches):
            if stage == 0:
                return [base_demand]
            parent_demand = parent_data.get("demand", base_demand)
            mean_growth = annual_growth_mean * stage_duration
            std_growth = annual_growth_std * np.sqrt(stage_duration)
            samples = rng.normal(mean_growth, std_growth, size=max(n_branches * 10, 50))
            samples = np.sort(samples)
            # Select representative quantiles
            indices = np.linspace(0, len(samples) - 1, n_branches, dtype=int)
            selected = samples[indices]
            return [parent_demand * (1 + g) for g in selected]

        return generator

    def capacity_factor_generator(
        self,
        base_cf: float,
        volatility: float = 0.03,
        trend: float = 0.001,
        stage_duration: int = 5,
    ) -> Callable:
        """Create a capacity factor scenario generator.

        Models capacity factor as a mean-reverting process with a
        long-term improvement trend.

        Parameters:
            base_cf: Baseline capacity factor (0 to 1).
            volatility: Annual volatility of capacity factor.
            trend: Annual improvement in capacity factor.
            stage_duration: Years per planning stage.

        Returns:
            Callable for use with ScenarioTree.build().
        """
        rng = self.rng

        def generator(stage, parent_data, _rng, n_branches):
            if stage == 0:
                return [base_cf]
            parent_cf = parent_data.get("capacity_factor", base_cf)
            trend_effect = trend * stage_duration
            noise = rng.normal(0, volatility * np.sqrt(stage_duration), size=max(n_branches * 10, 50))
            values = parent_cf + trend_effect + noise
            values = np.clip(values, 0.05, 0.95)
            values = np.sort(values)
            indices = np.linspace(0, len(values) - 1, n_branches, dtype=int)
            return [float(values[i]) for i in indices]

        return generator

    def cost_trajectory_generator(
        self,
        base_cost: float,
        annual_decline_mean: float = -0.03,
        annual_decline_std: float = 0.015,
        stage_duration: int = 5,
    ) -> Callable:
        """Create a technology cost trajectory generator.

        Models cost evolution as multiplicative random walk, suitable
        for representing learning-curve-driven cost reductions.

        Parameters:
            base_cost: Base cost in $/kW.
            annual_decline_mean: Mean annual cost change (negative = decline).
            annual_decline_std: Std. dev. of annual cost change rate.
            stage_duration: Years per planning stage.

        Returns:
            Callable for use with ScenarioTree.build().
        """
        rng = self.rng

        def generator(stage, parent_data, _rng, n_branches):
            if stage == 0:
                return [base_cost]
            parent_cost = parent_data.get("cost", base_cost)
            total_change_mean = annual_decline_mean * stage_duration
            total_change_std = annual_decline_std * np.sqrt(stage_duration)
            changes = rng.normal(total_change_mean, total_change_std, size=max(n_branches * 10, 50))
            values = parent_cost * (1 + changes)
            values = np.maximum(values, base_cost * 0.1)
            values = np.sort(values)
            indices = np.linspace(0, len(values) - 1, n_branches, dtype=int)
            return [float(values[i]) for i in indices]

        return generator

    def fuel_price_generator(
        self,
        base_price: float,
        annual_drift: float = 0.02,
        annual_volatility: float = 0.15,
        stage_duration: int = 5,
    ) -> Callable:
        """Create a fuel price scenario generator.

        Models fuel prices using geometric Brownian motion, which
        captures the heavy-tailed, mean-reverting behavior observed
        in natural gas markets.

        Parameters:
            base_price: Base fuel price in $/MMBtu.
            annual_drift: Mean annual log-price drift.
            annual_volatility: Annual log-price volatility.
            stage_duration: Years per planning stage.

        Returns:
            Callable for use with ScenarioTree.build().
        """
        rng = self.rng

        def generator(stage, parent_data, _rng, n_branches):
            if stage == 0:
                return [base_price]
            parent_price = parent_data.get("fuel_price", base_price)
            dt = stage_duration
            log_changes = rng.normal(
                (annual_drift - 0.5 * annual_volatility ** 2) * dt,
                annual_volatility * np.sqrt(dt),
                size=max(n_branches * 10, 50),
            )
            values = parent_price * np.exp(log_changes)
            values = np.maximum(values, 0.5)
            values = np.sort(values)
            indices = np.linspace(0, len(values) - 1, n_branches, dtype=int)
            return [float(values[i]) for i in indices]

        return generator

    def generate_energy_scenario_data(
        self,
        tree: ScenarioTree,
        assets: list,
        base_demand: float,
        demand_growth: float = 0.015,
        demand_volatility: float = 0.008,
        stage_duration: int = 5,
    ) -> Dict[int, Dict]:
        """Generate comprehensive scenario data for all tree nodes.

        Produces the node_params dictionary required by
        MultiStageStochasticModel, containing demand and per-asset
        cost/performance parameters at each node.

        Parameters:
            tree: A built ScenarioTree.
            assets: List of EnergyAsset objects.
            base_demand: Base annual energy demand in MWh.
            demand_growth: Mean annual demand growth rate.
            demand_volatility: Std. dev. of demand growth rate.
            stage_duration: Years per planning stage.

        Returns:
            Dictionary mapping node_id -> {"demand": float,
            asset_name: {"capital_cost": ..., ...}}.
        """
        rng = self.rng
        node_params = {}
        annual_demands: Dict[int, float] = {}

        for node_id in sorted(tree.nodes.keys()):
            node = tree.nodes[node_id]
            stage = node.stage
            t_years = stage * stage_duration

            # Demand: random walk from parent (track annual demand separately)
            if node.parent_id is not None:
                parent_annual = annual_demands[node.parent_id]
                growth = rng.normal(
                    demand_growth * stage_duration,
                    demand_volatility * np.sqrt(stage_duration),
                )
                annual_demand = parent_annual * (1 + growth)
            else:
                annual_demand = base_demand

            annual_demands[node_id] = annual_demand
            # Demand covers the entire stage period
            stage_demand = annual_demand * stage_duration

            node_entry = {"demand": stage_demand}

            for asset in assets:
                # Capital cost trajectory
                decline = asset.cost_decline_rate
                cost_noise = rng.normal(0, abs(decline) * 0.2 * t_years) if t_years > 0 else 0
                cap_cost = asset.capital_cost * ((1 + decline) ** t_years) * (1 + cost_noise)
                cap_cost = max(cap_cost, asset.capital_cost * 0.10)

                # Capacity factor with variability
                cf = asset.capacity_factor
                if cf > 0:
                    cf_noise = rng.normal(0, asset.cf_volatility)
                    cf = float(np.clip(cf + cf_noise, 0.05, 0.95))

                # Fuel cost
                fuel = asset.fuel_cost
                if fuel > 0:
                    fuel_noise = rng.normal(0, fuel * 0.08)
                    fuel = fuel * ((1 + 0.02) ** t_years) + fuel_noise
                    fuel = max(fuel, 0.5)

                node_entry[asset.name] = {
                    "capital_cost": cap_cost,
                    "fixed_om": asset.fixed_om,
                    "variable_om": asset.variable_om,
                    "capacity_factor": cf,
                    "fuel_cost": fuel,
                }

            node_params[node_id] = node_entry

        return node_params

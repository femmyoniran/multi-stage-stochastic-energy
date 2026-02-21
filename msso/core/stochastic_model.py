"""Multi-stage stochastic optimization model for energy planning.

Formulates and builds the extensive-form linear program for multi-stage
capacity expansion planning under uncertainty, incorporating the mean-CVaR
objective for risk management.
"""

import numpy as np
import pulp as pl
from typing import Dict, List, Optional, Any

from msso.core.scenario_tree import ScenarioTree
from msso.config import HOURS_PER_YEAR


class MultiStageStochasticModel:
    """Builds and manages the stochastic LP for energy infrastructure planning.

    The model uses a node-based formulation where decision variables are
    indexed by (asset, node) pairs. Non-anticipativity is enforced
    implicitly: all scenarios sharing the same ancestor node at a given
    stage will make identical decisions at that node.

    The objective minimizes a weighted combination of expected cost and
    CVaR of cost:

        min (1 - lambda) * E[cost] + lambda * CVaR_alpha(cost)

    Parameters:
        scenario_tree: A built ScenarioTree instance.
        assets: List of EnergyAsset objects.
        node_params: Dictionary mapping node_id -> parameter dictionary.
            Each entry contains "demand" (float) and per-asset sub-dicts
            with keys "capital_cost", "fixed_om", "variable_om",
            "capacity_factor", "fuel_cost".
        global_params: Dictionary of global parameters:
            - risk_aversion: float in [0, 1]
            - cvar_alpha: float in (0, 1)
            - discount_rate: float
            - stage_duration: int (years per stage)
            - budget_per_stage: float or dict {stage: float}
            - rps_targets: dict {stage: float}
            - initial_capacity: dict {asset_name: float}
            - max_capacity: dict {asset_name: float} (optional override)
    """

    def __init__(
        self,
        scenario_tree: ScenarioTree,
        assets: list,
        node_params: Dict[int, Dict],
        global_params: Dict[str, Any],
    ):
        self.tree = scenario_tree
        self.assets = assets
        self.asset_names = [a.name for a in assets]
        self.node_params = node_params
        self.params = global_params

        self.model: Optional[pl.LpProblem] = None
        self.invest_vars: Dict = {}
        self.generate_vars: Dict = {}
        self.capacity_vars: Dict = {}
        self.eta_var: Optional[pl.LpVariable] = None
        self.excess_vars: Dict = {}
        self.scenario_cost_exprs: Dict = {}
        self._solution: Optional[Dict] = None

    def build(self) -> pl.LpProblem:
        """Construct the extensive-form LP.

        Creates decision variables, the mean-CVaR objective, and all
        constraints (demand, capacity, budget, RPS, CVaR linearization).

        Returns:
            The PuLP LpProblem instance.
        """
        mdl = pl.LpProblem("MultiStageEnergyPlanning", pl.LpMinimize)

        risk_aversion = self.params.get("risk_aversion", 0.5)
        cvar_alpha = self.params.get("cvar_alpha", 0.95)
        discount_rate = self.params.get("discount_rate", 0.05)
        stage_duration = self.params.get("stage_duration", 5)
        initial_capacity = self.params.get("initial_capacity", {})
        hours = stage_duration * HOURS_PER_YEAR

        scenarios = self.tree.get_scenarios()
        scenario_probs = self.tree.get_scenario_probabilities()
        n_scenarios = len(scenarios)

        # ----- Decision variables -----
        for node_id in self.tree.nodes:
            for a_name in self.asset_names:
                self.invest_vars[a_name, node_id] = pl.LpVariable(
                    f"inv_{a_name}_{node_id}", lowBound=0
                )
                self.generate_vars[a_name, node_id] = pl.LpVariable(
                    f"gen_{a_name}_{node_id}", lowBound=0
                )
                self.capacity_vars[a_name, node_id] = pl.LpVariable(
                    f"cap_{a_name}_{node_id}", lowBound=0
                )

        self.eta_var = pl.LpVariable("eta")
        for s in range(n_scenarios):
            self.excess_vars[s] = pl.LpVariable(f"excess_{s}", lowBound=0)

        # ----- Scenario cost expressions -----
        for s_idx, path in enumerate(scenarios):
            cost_expr = pl.LpAffineExpression()
            for node_id in path:
                node = self.tree.get_node(node_id)
                stage = node.stage
                discount = 1.0 / (1.0 + discount_rate) ** (stage * stage_duration)

                for a_name in self.asset_names:
                    ap = self.node_params[node_id][a_name]
                    # Capital cost for new investment ($/kW * 1000 = $/MW)
                    cost_expr += discount * ap["capital_cost"] * 1000.0 * self.invest_vars[a_name, node_id]
                    # Fixed O&M over the stage period
                    cost_expr += discount * ap["fixed_om"] * 1000.0 * stage_duration * self.capacity_vars[a_name, node_id]
                    # Variable O&M + fuel cost per MWh generated
                    cost_expr += discount * (ap["variable_om"] + ap["fuel_cost"]) * self.generate_vars[a_name, node_id]

            self.scenario_cost_exprs[s_idx] = cost_expr

        # ----- Objective: (1 - lambda) * E[cost] + lambda * CVaR -----
        expected_cost = pl.lpSum(
            scenario_probs[s] * self.scenario_cost_exprs[s] for s in range(n_scenarios)
        )
        cvar_term = self.eta_var + (1.0 / (1.0 - cvar_alpha)) * pl.lpSum(
            scenario_probs[s] * self.excess_vars[s] for s in range(n_scenarios)
        )
        mdl += (1.0 - risk_aversion) * expected_cost + risk_aversion * cvar_term, "objective"

        # ----- Constraints -----
        renewable_names = [a.name for a in self.assets if a.is_renewable]

        for node_id, node in self.tree.nodes.items():
            stage = node.stage

            # Capacity evolution
            for a_name in self.asset_names:
                if node.parent_id is not None:
                    mdl += (
                        self.capacity_vars[a_name, node_id]
                        == self.capacity_vars[a_name, node.parent_id]
                        + self.invest_vars[a_name, node_id],
                        f"capevol_{a_name}_{node_id}",
                    )
                else:
                    init_cap = initial_capacity.get(a_name, 0.0)
                    mdl += (
                        self.capacity_vars[a_name, node_id]
                        == init_cap + self.invest_vars[a_name, node_id],
                        f"capinit_{a_name}_{node_id}",
                    )

            # Demand satisfaction
            demand = self.node_params[node_id].get("demand", 0.0)
            if demand > 0:
                mdl += (
                    pl.lpSum(
                        self.generate_vars[a_name, node_id]
                        for a_name in self.asset_names
                    )
                    >= demand,
                    f"demand_{node_id}",
                )

            # Generation capacity limits
            for a_name in self.asset_names:
                cf = self.node_params[node_id][a_name].get("capacity_factor", 0.0)
                if cf > 0:
                    mdl += (
                        self.generate_vars[a_name, node_id]
                        <= cf * self.capacity_vars[a_name, node_id] * hours,
                        f"gencap_{a_name}_{node_id}",
                    )
                else:
                    mdl += (
                        self.generate_vars[a_name, node_id] == 0,
                        f"genzero_{a_name}_{node_id}",
                    )

            # Budget constraint
            budget = self.params.get("budget_per_stage", float("inf"))
            if isinstance(budget, dict):
                budget = budget.get(stage, float("inf"))
            if budget < float("inf"):
                mdl += (
                    pl.lpSum(
                        self.node_params[node_id][a_name]["capital_cost"]
                        * 1000.0
                        * self.invest_vars[a_name, node_id]
                        for a_name in self.asset_names
                    )
                    <= budget,
                    f"budget_{node_id}",
                )

            # Renewable portfolio standard
            rps_targets = self.params.get("rps_targets", {})
            if isinstance(rps_targets, list):
                rps_targets = {i: v for i, v in enumerate(rps_targets)}
            if stage in rps_targets and renewable_names:
                rps = rps_targets[stage]
                mdl += (
                    pl.lpSum(
                        self.generate_vars[a_name, node_id]
                        for a_name in renewable_names
                    )
                    >= rps
                    * pl.lpSum(
                        self.generate_vars[a_name, node_id]
                        for a_name in self.asset_names
                    ),
                    f"rps_{node_id}",
                )

            # Maximum capacity
            for asset in self.assets:
                if asset.max_capacity < float("inf"):
                    mdl += (
                        self.capacity_vars[asset.name, node_id] <= asset.max_capacity,
                        f"maxcap_{asset.name}_{node_id}",
                    )

        # CVaR linearization constraints
        for s_idx in range(n_scenarios):
            mdl += (
                self.excess_vars[s_idx]
                >= self.scenario_cost_exprs[s_idx] - self.eta_var,
                f"cvar_{s_idx}",
            )

        self.model = mdl
        return mdl

    def solve(
        self,
        solver_name: str = "CBC",
        time_limit: int = 300,
        gap: float = 0.01,
        verbose: bool = False,
    ) -> str:
        """Solve the built optimization model.

        Parameters:
            solver_name: Solver to use ("CBC" or "GLPK").
            time_limit: Time limit in seconds.
            gap: Relative MIP gap tolerance.
            verbose: If True, print solver output.

        Returns:
            Solution status string.
        """
        if self.model is None:
            raise RuntimeError("Model not built. Call build() first.")

        from msso.core.solver import solve_model

        status = solve_model(
            self.model,
            solver_name=solver_name,
            time_limit=time_limit,
            gap=gap,
            verbose=verbose,
        )
        return status

    def get_solution(self) -> Optional[Dict]:
        """Extract the solution from a solved model.

        Returns:
            Dictionary with keys:
                - status: Solution status string
                - objective: Optimal objective value
                - investments: {(asset, node_id): MW}
                - generation: {(asset, node_id): MWh}
                - capacity: {(asset, node_id): MW}
                - scenario_costs: {scenario_idx: cost}
                - var: Value at Risk
                - cvar: Conditional Value at Risk
            Returns None if model is not solved optimally.
        """
        if self.model is None:
            return None
        if self.model.status != pl.constants.LpStatusOptimal:
            return None

        invest = {}
        generate = {}
        capacity = {}
        for key, var in self.invest_vars.items():
            invest[key] = var.varValue or 0.0
        for key, var in self.generate_vars.items():
            generate[key] = var.varValue or 0.0
        for key, var in self.capacity_vars.items():
            capacity[key] = var.varValue or 0.0

        scenario_costs = {}
        for s_idx, expr in self.scenario_cost_exprs.items():
            scenario_costs[s_idx] = pl.value(expr) or 0.0

        cvar_alpha = self.params.get("cvar_alpha", 0.95)
        probs = self.tree.get_scenario_probabilities()
        eta_val = self.eta_var.varValue or 0.0
        excess_sum = sum(
            probs[s] * (self.excess_vars[s].varValue or 0.0)
            for s in self.excess_vars
        )
        cvar_val = eta_val + excess_sum / (1.0 - cvar_alpha)

        self._solution = {
            "status": pl.LpStatus[self.model.status],
            "objective": pl.value(self.model.objective),
            "investments": invest,
            "generation": generate,
            "capacity": capacity,
            "scenario_costs": scenario_costs,
            "var": eta_val,
            "cvar": cvar_val,
        }
        return self._solution

    def get_investment_summary(self) -> Dict[str, Dict[int, float]]:
        """Summarize investment decisions by asset and stage.

        Returns average investment across scenarios at each stage.

        Returns:
            {asset_name: {stage: average_MW}}.
        """
        if self._solution is None:
            self.get_solution()
        if self._solution is None:
            return {}

        invest = self._solution["investments"]
        result = {a: {} for a in self.asset_names}

        for stage in range(self.tree.n_stages):
            nodes = self.tree.get_nodes_at_stage(stage)
            for a_name in self.asset_names:
                vals = [invest.get((a_name, n.node_id), 0.0) for n in nodes]
                probs = [n.probability for n in nodes]
                total_prob = sum(probs)
                if total_prob > 0:
                    avg = sum(v * p for v, p in zip(vals, probs)) / total_prob
                else:
                    avg = 0.0
                result[a_name][stage] = avg

        return result

    def get_generation_summary(self) -> Dict[str, Dict[int, float]]:
        """Summarize generation by asset and stage (probability-weighted average)."""
        if self._solution is None:
            self.get_solution()
        if self._solution is None:
            return {}

        gen = self._solution["generation"]
        result = {a: {} for a in self.asset_names}

        for stage in range(self.tree.n_stages):
            nodes = self.tree.get_nodes_at_stage(stage)
            for a_name in self.asset_names:
                vals = [gen.get((a_name, n.node_id), 0.0) for n in nodes]
                probs = [n.probability for n in nodes]
                total_prob = sum(probs)
                if total_prob > 0:
                    avg = sum(v * p for v, p in zip(vals, probs)) / total_prob
                else:
                    avg = 0.0
                result[a_name][stage] = avg

        return result

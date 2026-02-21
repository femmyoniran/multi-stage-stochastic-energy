"""High-level portfolio optimization interface.

Provides PortfolioOptimizer as the primary entry point for running
multi-stage stochastic energy portfolio optimization, and
OptimizationResult as a structured container for solution data.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Union

from msso.core.scenario_tree import ScenarioTree, ScenarioGenerator
from msso.core.stochastic_model import MultiStageStochasticModel
from msso.core.cvar import compute_cvar, compute_var, cvar_decomposition
from msso.config import (
    DEFAULT_DISCOUNT_RATE,
    DEFAULT_RISK_AVERSION,
    DEFAULT_CVAR_ALPHA,
    DEFAULT_N_BRANCHES,
    DEFAULT_SEED,
    HOURS_PER_YEAR,
)


@dataclass
class OptimizationResult:
    """Container for optimization results.

    Attributes:
        status: Solution status (e.g., "Optimal").
        objective: Optimal objective value.
        expected_cost: Expected total system cost across scenarios.
        var: Value at Risk at the specified confidence level.
        cvar: Conditional Value at Risk.
        investment_plan: DataFrame with investment decisions by stage.
        generation_mix: DataFrame with generation by asset and stage.
        capacity_plan: DataFrame with cumulative capacity by stage.
        scenario_costs: Array of total cost per scenario.
        scenario_probabilities: Array of scenario probabilities.
        risk_aversion: Risk aversion parameter used.
        cvar_alpha: CVaR confidence level used.
        model_stats: Dictionary of model statistics.
    """

    status: str
    objective: float
    expected_cost: float
    var: float
    cvar: float
    investment_plan: pd.DataFrame
    generation_mix: pd.DataFrame
    capacity_plan: pd.DataFrame
    scenario_costs: np.ndarray
    scenario_probabilities: np.ndarray
    risk_aversion: float
    cvar_alpha: float
    model_stats: Dict = field(default_factory=dict)

    def summary(self) -> str:
        """Return a formatted text summary of the optimization result."""
        lines = [
            "Optimization Result",
            "=" * 50,
            f"  Status:           {self.status}",
            f"  Objective:        ${self.objective:,.0f}",
            f"  Expected Cost:    ${self.expected_cost:,.0f}",
            f"  VaR (alpha={self.cvar_alpha}):  ${self.var:,.0f}",
            f"  CVaR (alpha={self.cvar_alpha}): ${self.cvar:,.0f}",
            f"  Risk Aversion:    {self.risk_aversion}",
            "",
            "Investment Plan (MW, probability-weighted average):",
        ]
        lines.append(self.investment_plan.to_string(float_format="%.1f"))
        lines.append("")
        lines.append("Cumulative Capacity (MW, probability-weighted average):")
        lines.append(self.capacity_plan.to_string(float_format="%.1f"))
        lines.append("")
        lines.append("Generation Mix (GWh, probability-weighted average):")
        gen_gwh = self.generation_mix / 1e3
        lines.append(gen_gwh.to_string(float_format="%.1f"))
        lines.append("")

        cost_arr = self.scenario_costs
        lines.append(f"Cost Distribution ({len(cost_arr)} scenarios):")
        lines.append(f"  Min:    ${cost_arr.min():,.0f}")
        lines.append(f"  Mean:   ${cost_arr.mean():,.0f}")
        lines.append(f"  Median: ${np.median(cost_arr):,.0f}")
        lines.append(f"  Max:    ${cost_arr.max():,.0f}")
        lines.append(f"  Std:    ${cost_arr.std():,.0f}")

        return "\n".join(lines)


class PortfolioOptimizer:
    """High-level interface for energy infrastructure portfolio optimization.

    Orchestrates scenario tree construction, data generation, model
    formulation, and solution extraction.

    Parameters:
        assets: List of EnergyAsset objects defining the technology portfolio.
        planning_horizon: Total planning horizon in years.
        stage_duration: Length of each planning stage in years.
        discount_rate: Annual real discount rate for cost discounting.
    """

    def __init__(
        self,
        assets: list,
        planning_horizon: int = 20,
        stage_duration: int = 5,
        discount_rate: float = DEFAULT_DISCOUNT_RATE,
    ):
        self.assets = assets
        self.planning_horizon = planning_horizon
        self.stage_duration = stage_duration
        self.discount_rate = discount_rate
        self.n_stages = planning_horizon // stage_duration

        if self.n_stages < 2:
            raise ValueError(
                "Planning horizon must span at least 2 stages. "
                f"Got {planning_horizon} years / {stage_duration} years per stage "
                f"= {self.n_stages} stages."
            )

        self._model: Optional[MultiStageStochasticModel] = None
        self._tree: Optional[ScenarioTree] = None

    def optimize(
        self,
        base_demand: float,
        demand_growth_rate: float = 0.015,
        demand_volatility: float = 0.008,
        budget_per_stage: Union[float, Dict[int, float]] = 2e9,
        rps_targets: Optional[Union[List[float], Dict[int, float]]] = None,
        initial_capacity: Optional[Dict[str, float]] = None,
        risk_aversion: float = DEFAULT_RISK_AVERSION,
        cvar_alpha: float = DEFAULT_CVAR_ALPHA,
        n_branches: Union[int, List[int]] = DEFAULT_N_BRANCHES,
        solver_name: str = "CBC",
        time_limit: int = 300,
        seed: Optional[int] = DEFAULT_SEED,
        verbose: bool = False,
    ) -> OptimizationResult:
        """Run the multi-stage stochastic optimization.

        Parameters:
            base_demand: Annual energy demand at stage 0, in MWh.
            demand_growth_rate: Mean annual demand growth rate.
            demand_volatility: Std. dev. of annual demand growth.
            budget_per_stage: Capital budget per stage ($), or dict by stage.
            rps_targets: Renewable portfolio standard targets. Either a list
                of fractions indexed by stage, or a dict {stage: fraction}.
            initial_capacity: Pre-existing capacity by asset name (MW).
            risk_aversion: Weight on CVaR in [0, 1]. 0 = risk-neutral,
                1 = fully risk-averse (minimize CVaR only).
            cvar_alpha: CVaR confidence level in (0, 1).
            n_branches: Branching factor for scenario tree.
            solver_name: Optimization solver to use.
            time_limit: Solver time limit in seconds.
            seed: Random seed for scenario generation.
            verbose: If True, print solver output.

        Returns:
            OptimizationResult with full solution details.
        """
        if initial_capacity is None:
            initial_capacity = {a.name: 0.0 for a in self.assets}

        if rps_targets is None:
            rps_targets = {}
        elif isinstance(rps_targets, list):
            rps_targets = {i: v for i, v in enumerate(rps_targets)}

        # Build scenario tree
        tree = ScenarioTree(n_stages=self.n_stages, branching=n_branches)
        tree.build(seed=seed)
        self._tree = tree

        # Generate scenario data
        gen = ScenarioGenerator(seed=seed)
        node_params = gen.generate_energy_scenario_data(
            tree=tree,
            assets=self.assets,
            base_demand=base_demand,
            demand_growth=demand_growth_rate,
            demand_volatility=demand_volatility,
            stage_duration=self.stage_duration,
        )

        # Set up global parameters
        global_params = {
            "risk_aversion": risk_aversion,
            "cvar_alpha": cvar_alpha,
            "discount_rate": self.discount_rate,
            "stage_duration": self.stage_duration,
            "budget_per_stage": budget_per_stage,
            "rps_targets": rps_targets,
            "initial_capacity": initial_capacity,
        }

        # Build and solve model
        model = MultiStageStochasticModel(
            scenario_tree=tree,
            assets=self.assets,
            node_params=node_params,
            global_params=global_params,
        )
        self._model = model

        model.build()
        status = model.solve(
            solver_name=solver_name,
            time_limit=time_limit,
            verbose=verbose,
        )

        solution = model.get_solution()
        if solution is None:
            return OptimizationResult(
                status=status,
                objective=float("inf"),
                expected_cost=float("inf"),
                var=float("inf"),
                cvar=float("inf"),
                investment_plan=pd.DataFrame(),
                generation_mix=pd.DataFrame(),
                capacity_plan=pd.DataFrame(),
                scenario_costs=np.array([]),
                scenario_probabilities=np.array([]),
                risk_aversion=risk_aversion,
                cvar_alpha=cvar_alpha,
            )

        # Build result DataFrames
        investment_plan = self._build_stage_summary(solution["investments"], tree)
        generation_mix = self._build_stage_summary(solution["generation"], tree)
        capacity_plan = self._build_stage_summary(solution["capacity"], tree)

        scenario_costs = np.array(
            [solution["scenario_costs"][s] for s in sorted(solution["scenario_costs"])]
        )
        scenario_probs = tree.get_scenario_probabilities()
        expected_cost = float(np.dot(scenario_probs, scenario_costs))

        from msso.core.solver import model_statistics

        return OptimizationResult(
            status=status,
            objective=solution["objective"],
            expected_cost=expected_cost,
            var=solution["var"],
            cvar=solution["cvar"],
            investment_plan=investment_plan,
            generation_mix=generation_mix,
            capacity_plan=capacity_plan,
            scenario_costs=scenario_costs,
            scenario_probabilities=scenario_probs,
            risk_aversion=risk_aversion,
            cvar_alpha=cvar_alpha,
            model_stats=model_statistics(model.model),
        )

    def compute_efficient_frontier(
        self,
        base_demand: float,
        n_points: int = 11,
        demand_growth_rate: float = 0.015,
        demand_volatility: float = 0.008,
        budget_per_stage: Union[float, Dict[int, float]] = 2e9,
        rps_targets: Optional[Union[List[float], Dict[int, float]]] = None,
        initial_capacity: Optional[Dict[str, float]] = None,
        cvar_alpha: float = DEFAULT_CVAR_ALPHA,
        n_branches: Union[int, List[int]] = DEFAULT_N_BRANCHES,
        seed: Optional[int] = DEFAULT_SEED,
        verbose: bool = False,
    ) -> pd.DataFrame:
        """Compute the mean-CVaR efficient frontier.

        Solves the optimization for a range of risk aversion values
        from 0 (risk-neutral) to 1 (pure CVaR minimization).

        Parameters:
            base_demand: Annual demand at stage 0 (MWh).
            n_points: Number of points on the frontier.
            (remaining parameters as in optimize())

        Returns:
            DataFrame with columns: risk_aversion, expected_cost, cvar,
            var, objective, plus per-asset stage-0 investment.
        """
        lambdas = np.linspace(0, 1, n_points)
        records = []

        for lam in lambdas:
            result = self.optimize(
                base_demand=base_demand,
                demand_growth_rate=demand_growth_rate,
                demand_volatility=demand_volatility,
                budget_per_stage=budget_per_stage,
                rps_targets=rps_targets,
                initial_capacity=initial_capacity,
                risk_aversion=float(lam),
                cvar_alpha=cvar_alpha,
                n_branches=n_branches,
                seed=seed,
                verbose=verbose,
            )

            record = {
                "risk_aversion": float(lam),
                "expected_cost": result.expected_cost,
                "cvar": result.cvar,
                "var": result.var,
                "objective": result.objective,
            }

            # Add stage-0 investments
            if not result.investment_plan.empty and "Stage 0" in result.investment_plan.columns:
                for asset_name in result.investment_plan.index:
                    record[f"invest_s0_{asset_name}"] = result.investment_plan.loc[
                        asset_name, "Stage 0"
                    ]

            records.append(record)

        return pd.DataFrame(records)

    def _build_stage_summary(
        self, var_dict: Dict, tree: ScenarioTree
    ) -> pd.DataFrame:
        """Build a DataFrame summarizing variable values by asset and stage.

        Takes probability-weighted averages across nodes at each stage.
        """
        asset_names = [a.name for a in self.assets]
        data = {}

        for stage in range(tree.n_stages):
            nodes = tree.get_nodes_at_stage(stage)
            col = f"Stage {stage}"
            stage_vals = {}
            for a_name in asset_names:
                vals = [var_dict.get((a_name, n.node_id), 0.0) for n in nodes]
                probs = np.array([n.probability for n in nodes])
                total_prob = probs.sum()
                if total_prob > 0:
                    avg = np.dot(vals, probs) / total_prob
                else:
                    avg = 0.0
                stage_vals[a_name] = avg
            data[col] = stage_vals

        return pd.DataFrame(data)

    @property
    def scenario_tree(self) -> Optional[ScenarioTree]:
        """Return the most recently built scenario tree."""
        return self._tree

    @property
    def model(self) -> Optional[MultiStageStochasticModel]:
        """Return the most recently built stochastic model."""
        return self._model

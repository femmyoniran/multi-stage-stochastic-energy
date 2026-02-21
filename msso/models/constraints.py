"""Constraint definitions for energy infrastructure planning models.

Provides classes that encapsulate common constraint types used in
capacity expansion planning. These are primarily used for documentation
and parameter grouping; the actual constraint logic is implemented
in MultiStageStochasticModel.build().
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Union


@dataclass
class DemandConstraint:
    """Demand satisfaction constraint parameters.

    Ensures that total generation meets or exceeds demand at every
    node in the scenario tree.

    Attributes:
        base_demand: Base annual energy demand in MWh.
        growth_rate: Mean annual demand growth rate.
        volatility: Standard deviation of annual demand growth.
        allow_unserved: If True, adds an unserved energy variable with
            a penalty cost (for feasibility).
        unserved_penalty: Penalty cost for unserved energy in $/MWh.
    """

    base_demand: float
    growth_rate: float = 0.015
    volatility: float = 0.008
    allow_unserved: bool = False
    unserved_penalty: float = 10000.0


@dataclass
class BudgetConstraint:
    """Capital budget constraint parameters.

    Limits total investment spending at each decision stage.

    Attributes:
        budget_per_stage: Capital budget per stage. Either a single float
            applied uniformly, or a dict mapping stage index to budget.
        cumulative_budget: Optional total budget across all stages.
    """

    budget_per_stage: Union[float, Dict[int, float]] = 2_000_000_000.0
    cumulative_budget: Optional[float] = None

    def get_stage_budget(self, stage: int) -> float:
        """Return the budget for a specific stage."""
        if isinstance(self.budget_per_stage, dict):
            return self.budget_per_stage.get(stage, float("inf"))
        return self.budget_per_stage


@dataclass
class RPSConstraint:
    """Renewable Portfolio Standard constraint parameters.

    Requires that a minimum fraction of total generation comes from
    qualifying renewable sources.

    Attributes:
        targets: RPS targets by stage. Either a list of fractions indexed
            by stage, or a dict {stage: fraction}.
        qualifying_assets: Names of assets that qualify as renewable.
            If None, uses the is_renewable flag on each EnergyAsset.
    """

    targets: Union[List[float], Dict[int, float]] = field(
        default_factory=lambda: {0: 0.20, 1: 0.30, 2: 0.40, 3: 0.50}
    )
    qualifying_assets: Optional[List[str]] = None

    def get_target(self, stage: int) -> float:
        """Return the RPS target for a specific stage."""
        if isinstance(self.targets, list):
            if stage < len(self.targets):
                return self.targets[stage]
            return self.targets[-1] if self.targets else 0.0
        return self.targets.get(stage, 0.0)


@dataclass
class EmissionConstraint:
    """Carbon emission constraint parameters.

    Limits total CO2 emissions from the generation portfolio.

    Attributes:
        emission_cap: Maximum annual emissions in metric tons CO2.
            Can be a single value or a dict {stage: cap} for declining caps.
        carbon_price: Carbon price in $/ton CO2 (used if modeling as a
            cost rather than a hard cap).
        use_as_cost: If True, model emissions as a cost term rather
            than a hard constraint.
    """

    emission_cap: Union[float, Dict[int, float]] = float("inf")
    carbon_price: float = 0.0
    use_as_cost: bool = False

    def get_cap(self, stage: int) -> float:
        """Return the emission cap for a specific stage."""
        if isinstance(self.emission_cap, dict):
            return self.emission_cap.get(stage, float("inf"))
        return self.emission_cap


@dataclass
class CapacityConstraint:
    """Technology-specific capacity constraints.

    Attributes:
        min_capacity: Minimum required installed capacity per asset (MW).
        max_capacity: Maximum allowed installed capacity per asset (MW).
        max_annual_build: Maximum new capacity per stage per asset (MW).
    """

    min_capacity: Dict[str, float] = field(default_factory=dict)
    max_capacity: Dict[str, float] = field(default_factory=dict)
    max_annual_build: Dict[str, float] = field(default_factory=dict)

    def get_max_capacity(self, asset_name: str) -> float:
        """Return the maximum capacity for an asset."""
        return self.max_capacity.get(asset_name, float("inf"))

    def get_min_capacity(self, asset_name: str) -> float:
        """Return the minimum capacity for an asset."""
        return self.min_capacity.get(asset_name, 0.0)

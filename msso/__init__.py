"""Multi-Stage Stochastic Optimization for Energy Infrastructure Planning.

Provides tools for constructing scenario trees, formulating multi-stage
stochastic programs with CVaR risk measures, and solving renewable energy
investment portfolio optimization problems.
"""

__version__ = "0.1.0"

from msso.core.scenario_tree import ScenarioTree, ScenarioNode, ScenarioGenerator
from msso.core.cvar import compute_cvar, compute_var
from msso.core.stochastic_model import MultiStageStochasticModel
from msso.core.solver import solve_model
from msso.models.energy_assets import (
    EnergyAsset,
    SolarPV,
    OnshoreWind,
    OffshoreWind,
    NaturalGasCCGT,
    BatteryStorage,
)
from msso.models.portfolio import PortfolioOptimizer, OptimizationResult

__all__ = [
    "ScenarioTree",
    "ScenarioNode",
    "ScenarioGenerator",
    "compute_cvar",
    "compute_var",
    "MultiStageStochasticModel",
    "solve_model",
    "EnergyAsset",
    "SolarPV",
    "OnshoreWind",
    "OffshoreWind",
    "NaturalGasCCGT",
    "BatteryStorage",
    "PortfolioOptimizer",
    "OptimizationResult",
]

# Multi-Stage Stochastic Optimization for Energy Infrastructure Planning

A Python library implementing multi-stage stochastic programming with Conditional Value at Risk (CVaR) for renewable energy investment portfolio optimization. The methodology follows the established framework for capacity expansion planning under uncertainty, combining scenario-tree-based stochastic models with coherent risk measures.

## Overview

Energy infrastructure planning decisions are inherently long-term and subject to deep uncertainty in demand growth, technology costs, fuel prices, and renewable resource availability. This library provides tools to:

- Construct multi-stage scenario trees representing the evolution of uncertainty
- Formulate and solve stochastic capacity expansion models with recourse
- Integrate CVaR as a coherent risk measure to control tail risk
- Compute mean-CVaR efficient frontiers for risk-return trade-off analysis
- Evaluate investment portfolios across U.S. utility-scale case studies

## Mathematical Formulation

The library solves the following multi-stage stochastic program:

```
min  (1 - lambda) * E[C(x, y)] + lambda * CVaR_alpha[C(x, y)]

subject to:
    sum_a y_{a,n} >= D_n                              (demand satisfaction)
    y_{a,n} <= CF_{a,n} * X_{a,n} * H                 (generation capacity)
    X_{a,n} = X_{a,parent(n)} + x_{a,n}               (capacity evolution)
    sum_a c_{a,n} * x_{a,n} <= B_{stage(n)}            (budget)
    sum_{a in RE} y_{a,n} >= RPS_{stage(n)} * sum_a y_{a,n}   (renewable portfolio standard)
    z_s >= C_s - eta,  z_s >= 0                        (CVaR linearization)
    x_{a,n}, y_{a,n}, X_{a,n} >= 0                    (non-negativity)
```

where:
- `x_{a,n}`: capacity investment in asset `a` at node `n` (MW)
- `y_{a,n}`: energy generation from asset `a` at node `n` (MWh)
- `X_{a,n}`: cumulative installed capacity (MW)
- `lambda`: risk aversion parameter in [0, 1]
- `alpha`: CVaR confidence level (e.g., 0.95)
- `C_s`: total discounted cost under scenario `s`
- `eta`, `z_s`: auxiliary variables for CVaR linearization

Non-anticipativity is enforced implicitly through the node-based formulation: all scenarios sharing the same history up to a given stage share the same decision node.

## Installation

```bash
pip install -e .
```

Or install dependencies directly:

```bash
pip install -r requirements.txt
```

### Dependencies

- Python >= 3.9
- numpy >= 1.21
- scipy >= 1.7
- pandas >= 1.3
- matplotlib >= 3.4
- seaborn >= 0.11
- PuLP >= 2.7

## Quick Start

```python
from msso.models.energy_assets import SolarPV, OnshoreWind, NaturalGasCCGT, BatteryStorage
from msso.models.portfolio import PortfolioOptimizer

# Define asset portfolio
assets = [
    SolarPV(capacity_factor=0.26),
    OnshoreWind(capacity_factor=0.35),
    NaturalGasCCGT(),
    BatteryStorage(),
]

# Configure optimizer
optimizer = PortfolioOptimizer(
    assets=assets,
    planning_horizon=20,
    stage_duration=5,
    discount_rate=0.05,
)

# Solve with risk-averse objective
result = optimizer.optimize(
    base_demand=50_000_000,       # 50 TWh annual demand
    demand_growth_rate=0.015,
    budget_per_stage=2e9,          # $2B per stage
    rps_targets=[0.20, 0.30, 0.40, 0.50],
    risk_aversion=0.5,
    cvar_alpha=0.95,
    n_branches=3,
    seed=42,
)

print(result.summary())
```

## Project Structure

```
multi-stage-stochastic-energy/
    msso/                           # Main package
        core/
            scenario_tree.py        # Scenario tree construction and manipulation
            stochastic_model.py     # Multi-stage stochastic program formulation
            cvar.py                 # CVaR computation and constraint generation
            solver.py               # Solver interface (PuLP/CBC)
        models/
            energy_assets.py        # Energy technology definitions
            portfolio.py            # Portfolio optimization interface
            constraints.py          # Constraint builders
        data/
            load_profiles.py        # Demand/load data generation
            cost_projections.py     # Technology cost projections
            renewable_resources.py  # Renewable resource characterization
        utils/
            plotting.py             # Visualization functions
            validation.py           # Input validation
        config.py                   # Default configuration
    notebooks/
        01_introduction.ipynb               # Methodology overview
        02_scenario_generation.ipynb        # Scenario tree construction
        03_portfolio_optimization.ipynb     # Basic optimization examples
        04_us_utility_case_study.ipynb      # U.S. utility case studies
    tests/                          # Test suite
    data/sample/                    # Sample input data
```

## Case Studies

The included Jupyter notebooks demonstrate the methodology on representative U.S. utility scenarios:

1. **Southwest Utility**: High solar irradiance region (Arizona/Nevada), examining solar-dominated portfolios with battery storage.

2. **Midwest Utility**: Strong onshore wind resources (Iowa/Kansas), evaluating wind-heavy portfolios with gas backup.

3. **Coastal Utility**: Offshore wind potential (Mid-Atlantic), analyzing diversified portfolios with emerging technologies.

Each case study evaluates the impact of risk aversion on optimal investment timing, technology mix, and total system cost.

## API Reference

### Core Classes

- `ScenarioTree`: Constructs and manages multi-stage scenario trees
- `ScenarioGenerator`: Generates stochastic parameter realizations
- `MultiStageStochasticModel`: Builds and solves the optimization problem
- `PortfolioOptimizer`: High-level interface for energy portfolio optimization

### Key Functions

- `compute_cvar(losses, alpha)`: Compute CVaR from a loss distribution
- `compute_var(losses, alpha)`: Compute Value at Risk
- `solve_model(model, solver, time_limit)`: Solve an optimization model

## References

- Birge, J.R. and Louveaux, F. (2011). *Introduction to Stochastic Programming*. Springer.
- Rockafellar, R.T. and Uryasev, S. (2000). Optimization of Conditional Value-at-Risk. *Journal of Risk*, 2(3), 21-42.
- Kaut, M. and Wallace, S.W. (2007). Evaluation of scenario-generation methods for stochastic programming. *Pacific Journal of Optimization*, 3(2), 257-271.
- NREL Annual Technology Baseline (ATB). https://atb.nrel.gov/



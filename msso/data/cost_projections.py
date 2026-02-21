"""Technology cost projections for energy planning.

Provides representative cost data and projection functions based on
NREL Annual Technology Baseline (ATB) and EIA Annual Energy Outlook
(AEO) reference scenarios. All costs are in 2024 real dollars.
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional, List


def get_nrel_atb_costs(scenario: str = "moderate") -> Dict[str, Dict[str, float]]:
    """Return technology cost parameters based on NREL ATB reference data.

    Parameters:
        scenario: Cost scenario - "conservative", "moderate", or "advanced".

    Returns:
        Dictionary mapping technology name to parameter dict with keys:
        capital_cost ($/kW), fixed_om ($/kW-yr), variable_om ($/MWh),
        lifetime (years), annual_decline_rate.
    """
    scenarios = {
        "conservative": {
            "solar_pv": {
                "capital_cost": 1350.0,
                "fixed_om": 20.0,
                "variable_om": 0.0,
                "lifetime": 30,
                "annual_decline_rate": -0.025,
            },
            "onshore_wind": {
                "capital_cost": 1450.0,
                "fixed_om": 28.0,
                "variable_om": 0.0,
                "lifetime": 25,
                "annual_decline_rate": -0.010,
            },
            "offshore_wind": {
                "capital_cost": 4000.0,
                "fixed_om": 90.0,
                "variable_om": 0.0,
                "lifetime": 25,
                "annual_decline_rate": -0.025,
            },
            "natural_gas_ccgt": {
                "capital_cost": 1150.0,
                "fixed_om": 14.0,
                "variable_om": 3.5,
                "lifetime": 30,
                "annual_decline_rate": 0.005,
            },
            "battery_storage": {
                "capital_cost": 1700.0,
                "fixed_om": 28.0,
                "variable_om": 0.5,
                "lifetime": 15,
                "annual_decline_rate": -0.040,
            },
        },
        "moderate": {
            "solar_pv": {
                "capital_cost": 1200.0,
                "fixed_om": 18.0,
                "variable_om": 0.0,
                "lifetime": 30,
                "annual_decline_rate": -0.040,
            },
            "onshore_wind": {
                "capital_cost": 1300.0,
                "fixed_om": 26.0,
                "variable_om": 0.0,
                "lifetime": 25,
                "annual_decline_rate": -0.020,
            },
            "offshore_wind": {
                "capital_cost": 3500.0,
                "fixed_om": 80.0,
                "variable_om": 0.0,
                "lifetime": 25,
                "annual_decline_rate": -0.040,
            },
            "natural_gas_ccgt": {
                "capital_cost": 1100.0,
                "fixed_om": 12.0,
                "variable_om": 3.5,
                "lifetime": 30,
                "annual_decline_rate": 0.0,
            },
            "battery_storage": {
                "capital_cost": 1500.0,
                "fixed_om": 25.0,
                "variable_om": 0.5,
                "lifetime": 15,
                "annual_decline_rate": -0.060,
            },
        },
        "advanced": {
            "solar_pv": {
                "capital_cost": 1000.0,
                "fixed_om": 15.0,
                "variable_om": 0.0,
                "lifetime": 30,
                "annual_decline_rate": -0.060,
            },
            "onshore_wind": {
                "capital_cost": 1150.0,
                "fixed_om": 22.0,
                "variable_om": 0.0,
                "lifetime": 25,
                "annual_decline_rate": -0.030,
            },
            "offshore_wind": {
                "capital_cost": 2800.0,
                "fixed_om": 65.0,
                "variable_om": 0.0,
                "lifetime": 25,
                "annual_decline_rate": -0.055,
            },
            "natural_gas_ccgt": {
                "capital_cost": 1050.0,
                "fixed_om": 11.0,
                "variable_om": 3.5,
                "lifetime": 30,
                "annual_decline_rate": 0.0,
            },
            "battery_storage": {
                "capital_cost": 1200.0,
                "fixed_om": 20.0,
                "variable_om": 0.5,
                "lifetime": 15,
                "annual_decline_rate": -0.080,
            },
        },
    }

    if scenario not in scenarios:
        raise ValueError(
            f"Unknown scenario '{scenario}'. Choose from: {list(scenarios.keys())}"
        )

    return scenarios[scenario]


def project_costs(
    base_costs: Dict[str, Dict[str, float]],
    years: int = 20,
    stage_duration: int = 5,
) -> pd.DataFrame:
    """Project technology costs forward over a planning horizon.

    Parameters:
        base_costs: Dictionary from get_nrel_atb_costs() or similar.
        years: Total projection horizon in years.
        stage_duration: Length of each planning stage in years.

    Returns:
        DataFrame with multi-level columns (technology, parameter) and
        index of year numbers.
    """
    n_stages = years // stage_duration
    records = []

    for stage in range(n_stages):
        t = stage * stage_duration
        row = {"stage": stage, "year": t}
        for tech, params in base_costs.items():
            decline = params.get("annual_decline_rate", 0.0)
            projected_cc = params["capital_cost"] * (1 + decline) ** t
            projected_cc = max(projected_cc, params["capital_cost"] * 0.10)
            row[f"{tech}_capital_cost"] = projected_cc
            row[f"{tech}_fixed_om"] = params["fixed_om"]
            row[f"{tech}_variable_om"] = params["variable_om"]
        records.append(row)

    return pd.DataFrame(records).set_index("stage")


def get_fuel_price_projections(
    base_gas_price: float = 3.5,
    years: int = 20,
    annual_escalation: float = 0.02,
    heat_rate: float = 6.4,
) -> pd.DataFrame:
    """Project natural gas fuel costs over the planning horizon.

    Parameters:
        base_gas_price: Base natural gas price in $/MMBtu.
        years: Projection horizon in years.
        annual_escalation: Annual real price escalation rate.
        heat_rate: Plant heat rate in MMBtu/MWh.

    Returns:
        DataFrame with columns: year, gas_price_mmbtu, fuel_cost_mwh.
    """
    data = []
    for y in range(years + 1):
        price = base_gas_price * (1 + annual_escalation) ** y
        fuel_mwh = price * heat_rate
        data.append({
            "year": y,
            "gas_price_mmbtu": price,
            "fuel_cost_mwh": fuel_mwh,
        })
    return pd.DataFrame(data).set_index("year")


def get_regional_cost_adjustments() -> Dict[str, Dict[str, float]]:
    """Return regional capital cost adjustment factors for the U.S.

    These multipliers reflect differences in labor costs, permitting,
    and interconnection expenses across regions.

    Returns:
        Dictionary mapping region to {technology: multiplier}.
    """
    return {
        "southwest": {
            "solar_pv": 0.95,
            "onshore_wind": 1.10,
            "offshore_wind": 1.30,
            "natural_gas_ccgt": 1.00,
            "battery_storage": 0.95,
        },
        "midwest": {
            "solar_pv": 1.00,
            "onshore_wind": 0.90,
            "offshore_wind": 1.25,
            "natural_gas_ccgt": 0.95,
            "battery_storage": 1.00,
        },
        "southeast": {
            "solar_pv": 0.98,
            "onshore_wind": 1.15,
            "offshore_wind": 1.20,
            "natural_gas_ccgt": 0.95,
            "battery_storage": 1.00,
        },
        "northeast": {
            "solar_pv": 1.10,
            "onshore_wind": 1.05,
            "offshore_wind": 1.00,
            "natural_gas_ccgt": 1.10,
            "battery_storage": 1.05,
        },
        "west_coast": {
            "solar_pv": 1.05,
            "onshore_wind": 1.00,
            "offshore_wind": 1.10,
            "natural_gas_ccgt": 1.15,
            "battery_storage": 1.00,
        },
    }

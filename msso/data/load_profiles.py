"""Load profile and demand data generation.

Provides functions for generating synthetic load profiles and demand
growth scenarios representative of U.S. utility service territories.
Load shapes are based on typical profiles from EIA Form 861 and
FERC Form 714 data.
"""

import numpy as np
import pandas as pd
from typing import Optional, Dict, List


def generate_load_profile(
    annual_demand_mwh: float,
    peak_to_average: float = 1.6,
    seasonal_amplitude: float = 0.15,
    hours: int = 8760,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Generate a synthetic hourly load profile.

    Constructs an hourly load shape using a combination of sinusoidal
    seasonal and diurnal patterns with random noise, scaled to match
    the specified annual energy and peak-to-average ratio.

    Parameters:
        annual_demand_mwh: Total annual energy demand in MWh.
        peak_to_average: Ratio of peak hourly demand to average.
        seasonal_amplitude: Amplitude of seasonal variation (fraction of mean).
        hours: Number of hours in the profile (default 8760).
        seed: Random seed for noise generation.

    Returns:
        Array of hourly demand values in MW.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(hours)

    # Seasonal pattern (summer peak, winter secondary peak)
    day_of_year = t / 24.0
    seasonal = 1.0 + seasonal_amplitude * np.sin(2 * np.pi * (day_of_year - 90) / 365)

    # Diurnal pattern (morning ramp, afternoon peak, evening decline)
    hour_of_day = t % 24
    diurnal = (
        0.7
        + 0.2 * np.sin(2 * np.pi * (hour_of_day - 6) / 24)
        + 0.1 * np.sin(4 * np.pi * (hour_of_day - 12) / 24)
    )

    # Weekday/weekend effect (slight reduction on weekends)
    day_of_week = (t // 24) % 7
    weekend = np.where(day_of_week >= 5, 0.92, 1.0)

    # Raw profile
    profile = seasonal * diurnal * weekend

    # Add noise
    noise = rng.normal(0, 0.02, size=hours)
    profile = profile * (1 + noise)
    profile = np.maximum(profile, 0.3)

    # Scale to match annual demand
    avg_demand = annual_demand_mwh / hours
    profile = profile / profile.mean() * avg_demand

    # Adjust to match peak-to-average ratio
    current_ratio = profile.max() / profile.mean()
    if current_ratio > 0:
        # Stretch the peaks
        deviation = profile - profile.mean()
        scale_factor = peak_to_average / current_ratio
        profile = profile.mean() + deviation * scale_factor
        profile = np.maximum(profile, 0.1 * avg_demand)
        # Re-normalize to match annual demand
        profile = profile / profile.sum() * annual_demand_mwh

    return profile


def generate_demand_scenarios(
    base_demand: float,
    n_years: int = 20,
    growth_mean: float = 0.015,
    growth_std: float = 0.008,
    n_scenarios: int = 100,
    seed: Optional[int] = None,
) -> pd.DataFrame:
    """Generate demand growth scenarios as annual demand trajectories.

    Models demand evolution as a multiplicative random walk with
    log-normally distributed annual growth rates.

    Parameters:
        base_demand: Initial annual demand in MWh.
        n_years: Number of years to project.
        growth_mean: Mean annual growth rate.
        growth_std: Standard deviation of annual growth rate.
        n_scenarios: Number of scenarios to generate.
        seed: Random seed.

    Returns:
        DataFrame with shape (n_years + 1, n_scenarios). Index is year
        number (0 to n_years), columns are scenario indices.
    """
    rng = np.random.default_rng(seed)

    demand = np.zeros((n_years + 1, n_scenarios))
    demand[0, :] = base_demand

    for y in range(1, n_years + 1):
        growth = rng.normal(growth_mean, growth_std, size=n_scenarios)
        demand[y, :] = demand[y - 1, :] * (1 + growth)

    df = pd.DataFrame(
        demand,
        index=range(n_years + 1),
        columns=[f"scenario_{i}" for i in range(n_scenarios)],
    )
    df.index.name = "year"
    return df


def get_regional_demand_data() -> Dict[str, Dict]:
    """Return representative demand parameters for U.S. regions.

    Values are approximate and based on EIA data for medium-sized
    utility service territories.

    Returns:
        Dictionary mapping region name to parameter dict with keys:
        base_demand (MWh), peak_to_average, growth_rate.
    """
    return {
        "southwest": {
            "base_demand": 55_000_000,
            "peak_to_average": 1.7,
            "growth_rate": 0.020,
            "description": "High cooling load, strong population growth",
        },
        "midwest": {
            "base_demand": 45_000_000,
            "peak_to_average": 1.5,
            "growth_rate": 0.010,
            "description": "Moderate load, stable population",
        },
        "southeast": {
            "base_demand": 60_000_000,
            "peak_to_average": 1.6,
            "growth_rate": 0.018,
            "description": "High cooling and heating loads",
        },
        "northeast": {
            "base_demand": 50_000_000,
            "peak_to_average": 1.5,
            "growth_rate": 0.008,
            "description": "Moderate load, slow growth, electrification potential",
        },
        "west_coast": {
            "base_demand": 52_000_000,
            "peak_to_average": 1.4,
            "growth_rate": 0.012,
            "description": "Mild climate, aggressive RPS targets",
        },
    }

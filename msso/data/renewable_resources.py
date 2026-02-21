"""Renewable resource characterization data.

Provides representative solar irradiance and wind speed data for
different U.S. regions, along with functions to convert resource
measurements to capacity factors.
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional


def get_solar_resource(region: str = "southwest") -> Dict[str, float]:
    """Return solar resource parameters for a U.S. region.

    Parameters are representative of utility-scale single-axis tracking
    PV installations. Global Horizontal Irradiance (GHI) values are
    based on NREL National Solar Radiation Database (NSRDB) averages.

    Parameters:
        region: U.S. region identifier.

    Returns:
        Dictionary with keys: ghi (kWh/m2/day), capacity_factor,
        variability, latitude, description.
    """
    resources = {
        "southwest": {
            "ghi": 6.5,
            "capacity_factor": 0.28,
            "variability": 0.02,
            "latitude": 33.5,
            "description": "Desert Southwest (AZ, NV, NM). High DNI with minimal cloud cover.",
        },
        "southeast": {
            "ghi": 5.0,
            "capacity_factor": 0.22,
            "variability": 0.04,
            "latitude": 33.0,
            "description": "Southeast (GA, SC, FL). Moderate resource with afternoon convective clouds.",
        },
        "midwest": {
            "ghi": 4.5,
            "capacity_factor": 0.20,
            "variability": 0.04,
            "latitude": 41.0,
            "description": "Upper Midwest (IA, IL, MN). Seasonal variation with winter cloud cover.",
        },
        "northeast": {
            "ghi": 4.2,
            "capacity_factor": 0.18,
            "variability": 0.05,
            "latitude": 42.0,
            "description": "Northeast (NY, MA, PA). Lower resource with significant seasonal swing.",
        },
        "west_coast": {
            "ghi": 5.5,
            "capacity_factor": 0.25,
            "variability": 0.03,
            "latitude": 37.0,
            "description": "California/Oregon. Good resource in Central Valley, marine layer on coast.",
        },
    }

    if region not in resources:
        raise ValueError(f"Unknown region '{region}'. Choose from: {list(resources.keys())}")
    return resources[region]


def get_wind_resource(region: str = "midwest") -> Dict[str, float]:
    """Return wind resource parameters for a U.S. region.

    Parameters are representative of modern utility-scale wind turbines
    (hub height 100m+). Wind speed data based on NREL Wind Integration
    National Dataset (WIND) Toolkit.

    Parameters:
        region: U.S. region identifier.

    Returns:
        Dictionary with keys: mean_wind_speed (m/s at hub height),
        capacity_factor, variability, wind_class, description.
    """
    resources = {
        "midwest": {
            "mean_wind_speed": 8.5,
            "capacity_factor": 0.40,
            "variability": 0.04,
            "wind_class": 4,
            "description": "Great Plains (KS, IA, NE). Excellent onshore wind corridor.",
        },
        "southwest": {
            "mean_wind_speed": 6.5,
            "capacity_factor": 0.28,
            "variability": 0.05,
            "wind_class": 2,
            "description": "Desert Southwest. Moderate onshore, some ridge-top sites.",
        },
        "southeast": {
            "mean_wind_speed": 5.5,
            "capacity_factor": 0.22,
            "variability": 0.06,
            "wind_class": 1,
            "description": "Southeast. Limited onshore resource, offshore potential growing.",
        },
        "northeast": {
            "mean_wind_speed": 7.0,
            "capacity_factor": 0.32,
            "variability": 0.05,
            "wind_class": 3,
            "description": "Northeast ridgelines and offshore. Strong offshore wind potential.",
        },
        "west_coast": {
            "mean_wind_speed": 7.5,
            "capacity_factor": 0.35,
            "variability": 0.04,
            "wind_class": 3,
            "description": "Pacific coast passes and ridges. Strong consistent winds.",
        },
        "offshore_atlantic": {
            "mean_wind_speed": 9.0,
            "capacity_factor": 0.45,
            "variability": 0.03,
            "wind_class": 6,
            "description": "Mid-Atlantic offshore. High, consistent wind speeds.",
        },
        "offshore_gulf": {
            "mean_wind_speed": 7.5,
            "capacity_factor": 0.38,
            "variability": 0.04,
            "wind_class": 4,
            "description": "Gulf of Mexico. Moderate resource, hurricane risk.",
        },
    }

    if region not in resources:
        raise ValueError(f"Unknown region '{region}'. Choose from: {list(resources.keys())}")
    return resources[region]


def get_regional_resources(region: str) -> Dict[str, Dict]:
    """Return combined solar and wind resource data for a region.

    Parameters:
        region: U.S. region identifier.

    Returns:
        Dictionary with keys "solar" and "wind", each containing
        resource parameter dictionaries.
    """
    result = {}
    try:
        result["solar"] = get_solar_resource(region)
    except ValueError:
        result["solar"] = None
    try:
        result["wind"] = get_wind_resource(region)
    except ValueError:
        result["wind"] = None
    return result


def capacity_factor_from_wind_speed(
    mean_speed: float,
    rated_speed: float = 12.0,
    cut_in: float = 3.0,
    cut_out: float = 25.0,
    weibull_k: float = 2.0,
) -> float:
    """Estimate annual capacity factor from mean wind speed.

    Uses a Weibull distribution for wind speed and a simplified
    power curve to estimate the capacity factor.

    Parameters:
        mean_speed: Mean wind speed at hub height (m/s).
        rated_speed: Rated wind speed of the turbine (m/s).
        cut_in: Cut-in wind speed (m/s).
        cut_out: Cut-out wind speed (m/s).
        weibull_k: Weibull shape parameter.

    Returns:
        Estimated capacity factor (0 to 1).
    """
    # Weibull scale parameter from mean
    from scipy.special import gamma
    c = mean_speed / gamma(1 + 1 / weibull_k)

    # Numerical integration over wind speed distribution
    speeds = np.linspace(0, 40, 4000)
    ds = speeds[1] - speeds[0]

    # Weibull PDF
    pdf = (weibull_k / c) * (speeds / c) ** (weibull_k - 1) * np.exp(-((speeds / c) ** weibull_k))

    # Simplified power curve
    power = np.zeros_like(speeds)
    mask_cubic = (speeds >= cut_in) & (speeds < rated_speed)
    mask_rated = (speeds >= rated_speed) & (speeds <= cut_out)
    power[mask_cubic] = ((speeds[mask_cubic] - cut_in) / (rated_speed - cut_in)) ** 3
    power[mask_rated] = 1.0

    cf = np.sum(power * pdf * ds)
    return float(np.clip(cf, 0, 1))


def generate_hourly_solar_profile(
    capacity_factor: float,
    latitude: float = 35.0,
    n_hours: int = 8760,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Generate a synthetic hourly solar generation profile.

    Parameters:
        capacity_factor: Target annual capacity factor.
        latitude: Site latitude in degrees.
        n_hours: Number of hours to generate.
        seed: Random seed.

    Returns:
        Array of hourly capacity factors (0 to 1).
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n_hours)
    hour_of_day = t % 24
    day_of_year = t / 24.0

    # Solar elevation approximation
    declination = 23.45 * np.sin(2 * np.pi * (day_of_year - 81) / 365)
    hour_angle = 15.0 * (hour_of_day - 12)  # degrees from noon
    lat_rad = np.radians(latitude)
    dec_rad = np.radians(declination)
    ha_rad = np.radians(hour_angle)

    sin_elevation = (
        np.sin(lat_rad) * np.sin(dec_rad)
        + np.cos(lat_rad) * np.cos(dec_rad) * np.cos(ha_rad)
    )
    sin_elevation = np.maximum(sin_elevation, 0)

    # Cloud cover variation
    cloud_factor = 1.0 - 0.3 * rng.beta(2, 5, size=n_hours)

    profile = sin_elevation * cloud_factor
    profile = np.maximum(profile, 0)

    # Scale to match target capacity factor
    if profile.mean() > 0:
        profile = profile / profile.mean() * capacity_factor

    return np.clip(profile, 0, 1)


def generate_hourly_wind_profile(
    capacity_factor: float,
    n_hours: int = 8760,
    diurnal_amplitude: float = 0.1,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Generate a synthetic hourly wind generation profile.

    Parameters:
        capacity_factor: Target annual capacity factor.
        n_hours: Number of hours to generate.
        diurnal_amplitude: Amplitude of diurnal wind pattern.
        seed: Random seed.

    Returns:
        Array of hourly capacity factors (0 to 1).
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n_hours)
    hour_of_day = t % 24
    day_of_year = t / 24.0

    # Seasonal pattern (stronger in spring/fall)
    seasonal = 1.0 + 0.15 * np.cos(2 * np.pi * (day_of_year - 90) / 365)

    # Diurnal pattern (wind often stronger at night in plains)
    diurnal = 1.0 + diurnal_amplitude * np.sin(2 * np.pi * (hour_of_day - 3) / 24)

    # Turbulence / weather system variability
    # Use autoregressive noise for temporal correlation
    ar_noise = np.zeros(n_hours)
    ar_noise[0] = rng.normal(0, 0.15)
    for i in range(1, n_hours):
        ar_noise[i] = 0.95 * ar_noise[i - 1] + rng.normal(0, 0.05)

    profile = seasonal * diurnal * (1 + ar_noise)
    profile = np.maximum(profile, 0)

    # Scale to target CF
    if profile.mean() > 0:
        profile = profile / profile.mean() * capacity_factor

    return np.clip(profile, 0, 1)

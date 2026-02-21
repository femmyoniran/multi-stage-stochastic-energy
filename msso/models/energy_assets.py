"""Energy asset definitions for capacity expansion planning.

Defines technology-specific parameters for generation and storage assets,
based on representative values from the NREL Annual Technology Baseline
and EIA cost surveys. All cost figures are in 2024 real dollars.
"""

from dataclasses import dataclass
from typing import Optional


@dataclass
class EnergyAsset:
    """Represents a generation or storage technology.

    Attributes:
        name: Unique identifier string for the asset type.
        capital_cost: Overnight capital cost in $/kW.
        fixed_om: Fixed operations and maintenance cost in $/kW-year.
        variable_om: Variable O&M cost in $/MWh.
        capacity_factor: Expected annual capacity factor (0 to 1).
        fuel_cost: Fuel cost in $/MWh of electricity output (0 for renewables).
        is_renewable: Whether the asset qualifies under renewable portfolio standards.
        max_capacity: Maximum installable capacity in MW (inf for unconstrained).
        lifetime: Expected asset lifetime in years.
        emission_rate: CO2 emission rate in metric tons per MWh.
        cost_decline_rate: Expected annual fractional change in capital cost
            (negative values indicate cost decline).
        cf_volatility: Annual standard deviation of capacity factor variability.
    """

    name: str
    capital_cost: float
    fixed_om: float
    variable_om: float
    capacity_factor: float
    fuel_cost: float
    is_renewable: bool
    max_capacity: float
    lifetime: int
    emission_rate: float
    cost_decline_rate: float
    cf_volatility: float

    def annualized_capital_cost(self, discount_rate: float = 0.05) -> float:
        """Compute the annualized capital cost using the capital recovery factor.

        Parameters:
            discount_rate: Annual real discount rate.

        Returns:
            Annualized capital cost in $/kW-year.
        """
        r = discount_rate
        n = self.lifetime
        if r <= 0:
            return self.capital_cost / n
        crf = r * (1 + r) ** n / ((1 + r) ** n - 1)
        return self.capital_cost * crf

    def lcoe(self, discount_rate: float = 0.05) -> float:
        """Compute the Levelized Cost of Energy.

        Parameters:
            discount_rate: Annual real discount rate.

        Returns:
            LCOE in $/MWh. Returns inf if capacity factor is zero.
        """
        if self.capacity_factor <= 0:
            return float("inf")
        annual_energy = self.capacity_factor * 8760  # MWh per MW-year
        annual_fixed = (
            self.annualized_capital_cost(discount_rate) * 1000  # $/kW -> $/MW
            + self.fixed_om * 1000
        )
        annual_variable = (self.variable_om + self.fuel_cost) * annual_energy
        return (annual_fixed + annual_variable) / annual_energy

    def projected_capital_cost(self, years: int) -> float:
        """Project capital cost forward by a number of years.

        Parameters:
            years: Number of years into the future.

        Returns:
            Projected capital cost in $/kW.
        """
        projected = self.capital_cost * (1 + self.cost_decline_rate) ** years
        return max(projected, self.capital_cost * 0.10)

    def __repr__(self) -> str:
        return (
            f"EnergyAsset(name='{self.name}', cap_cost={self.capital_cost:.0f} $/kW, "
            f"cf={self.capacity_factor:.2f}, lcoe={self.lcoe():.1f} $/MWh)"
        )


def SolarPV(
    capacity_factor: float = 0.25,
    capital_cost: float = 1200.0,
    max_capacity: float = 10000.0,
) -> EnergyAsset:
    """Create a utility-scale solar PV asset.

    Default parameters reflect single-axis tracking systems in moderate
    solar resource areas. Capital costs and performance correspond to
    the NREL ATB moderate scenario.

    Parameters:
        capacity_factor: Annual average capacity factor.
        capital_cost: Overnight capital cost in $/kW.
        max_capacity: Maximum installable capacity in MW.
    """
    return EnergyAsset(
        name="solar_pv",
        capital_cost=capital_cost,
        fixed_om=18.0,
        variable_om=0.0,
        capacity_factor=capacity_factor,
        fuel_cost=0.0,
        is_renewable=True,
        max_capacity=max_capacity,
        lifetime=30,
        emission_rate=0.0,
        cost_decline_rate=-0.04,
        cf_volatility=0.03,
    )


def OnshoreWind(
    capacity_factor: float = 0.35,
    capital_cost: float = 1300.0,
    max_capacity: float = 8000.0,
) -> EnergyAsset:
    """Create an onshore wind asset.

    Default parameters represent modern 3+ MW turbines in Class 3-4
    wind resource areas. Cost and performance based on NREL ATB.

    Parameters:
        capacity_factor: Annual average capacity factor.
        capital_cost: Overnight capital cost in $/kW.
        max_capacity: Maximum installable capacity in MW.
    """
    return EnergyAsset(
        name="onshore_wind",
        capital_cost=capital_cost,
        fixed_om=26.0,
        variable_om=0.0,
        capacity_factor=capacity_factor,
        fuel_cost=0.0,
        is_renewable=True,
        max_capacity=max_capacity,
        lifetime=25,
        emission_rate=0.0,
        cost_decline_rate=-0.02,
        cf_volatility=0.04,
    )


def OffshoreWind(
    capacity_factor: float = 0.45,
    capital_cost: float = 3500.0,
    max_capacity: float = 5000.0,
) -> EnergyAsset:
    """Create an offshore wind asset.

    Default parameters represent fixed-bottom installations in
    mid-Atlantic or New England sites. Capital costs include
    transmission interconnection.

    Parameters:
        capacity_factor: Annual average capacity factor.
        capital_cost: Overnight capital cost in $/kW.
        max_capacity: Maximum installable capacity in MW.
    """
    return EnergyAsset(
        name="offshore_wind",
        capital_cost=capital_cost,
        fixed_om=80.0,
        variable_om=0.0,
        capacity_factor=capacity_factor,
        fuel_cost=0.0,
        is_renewable=True,
        max_capacity=max_capacity,
        lifetime=25,
        emission_rate=0.0,
        cost_decline_rate=-0.04,
        cf_volatility=0.03,
    )


def NaturalGasCCGT(
    capital_cost: float = 1100.0,
    fuel_cost_per_mwh: float = 22.0,
    max_capacity: float = 15000.0,
) -> EnergyAsset:
    """Create a natural gas combined-cycle gas turbine (CCGT) asset.

    Default fuel cost of $22/MWh corresponds to approximately $3.4/MMBtu
    at a heat rate of 6.4 MMBtu/MWh.

    Parameters:
        capital_cost: Overnight capital cost in $/kW.
        fuel_cost_per_mwh: Fuel cost in $/MWh of electricity output.
        max_capacity: Maximum installable capacity in MW.
    """
    return EnergyAsset(
        name="natural_gas_ccgt",
        capital_cost=capital_cost,
        fixed_om=12.0,
        variable_om=3.5,
        capacity_factor=0.85,
        fuel_cost=fuel_cost_per_mwh,
        is_renewable=False,
        max_capacity=max_capacity,
        lifetime=30,
        emission_rate=0.37,
        cost_decline_rate=0.0,
        cf_volatility=0.02,
    )


def BatteryStorage(
    capital_cost: float = 1500.0,
    duration_hours: float = 4.0,
    max_capacity: float = 5000.0,
) -> EnergyAsset:
    """Create a lithium-ion battery energy storage system.

    The capacity factor for storage reflects the fraction of time the
    system can discharge at rated power, adjusted for round-trip
    efficiency. A 4-hour system with daily cycling achieves an
    effective capacity factor around 0.15.

    Parameters:
        capital_cost: Overnight capital cost in $/kW (power capacity).
        duration_hours: Discharge duration at rated power (hours).
        max_capacity: Maximum installable power capacity in MW.
    """
    # Effective CF = (duration_hours / 24) * round_trip_efficiency * utilization
    effective_cf = (duration_hours / 24.0) * 0.85 * 0.90
    return EnergyAsset(
        name="battery_storage",
        capital_cost=capital_cost,
        fixed_om=25.0,
        variable_om=0.5,
        capacity_factor=effective_cf,
        fuel_cost=0.0,
        is_renewable=True,  # Counts toward RPS when paired with renewables
        max_capacity=max_capacity,
        lifetime=15,
        emission_rate=0.0,
        cost_decline_rate=-0.06,
        cf_volatility=0.02,
    )


def get_default_assets() -> list:
    """Return a list of default energy assets for portfolio optimization."""
    return [
        SolarPV(),
        OnshoreWind(),
        NaturalGasCCGT(),
        BatteryStorage(),
    ]


def get_full_asset_portfolio() -> list:
    """Return all available asset types including offshore wind."""
    return [
        SolarPV(),
        OnshoreWind(),
        OffshoreWind(),
        NaturalGasCCGT(),
        BatteryStorage(),
    ]

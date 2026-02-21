"""Default configuration parameters for energy planning models."""

# Planning horizon defaults
DEFAULT_PLANNING_HORIZON = 20  # years
DEFAULT_STAGE_DURATION = 5     # years per stage
DEFAULT_DISCOUNT_RATE = 0.05   # annual real discount rate

# Scenario tree defaults
DEFAULT_N_BRANCHES = 3
DEFAULT_SEED = 42

# Risk measure defaults
DEFAULT_RISK_AVERSION = 0.5   # lambda in [0, 1]
DEFAULT_CVAR_ALPHA = 0.95     # confidence level for CVaR

# Solver defaults
DEFAULT_SOLVER = "CBC"
DEFAULT_TIME_LIMIT = 300      # seconds
DEFAULT_MIP_GAP = 0.01        # 1% relative gap

# Unit conversions
HOURS_PER_YEAR = 8760
KW_TO_MW = 1000.0
MMBTU_PER_MWH_GAS = 6.4      # average heat rate for CCGT

# Demand defaults (MWh)
DEFAULT_BASE_DEMAND = 50_000_000  # 50 TWh
DEFAULT_DEMAND_GROWTH = 0.015     # 1.5% annual growth
DEFAULT_DEMAND_VOLATILITY = 0.008

# Budget defaults
DEFAULT_BUDGET_PER_STAGE = 2_000_000_000  # $2B per stage

# Renewable portfolio standard defaults
DEFAULT_RPS_TARGETS = {
    0: 0.20,
    1: 0.30,
    2: 0.40,
    3: 0.50,
}

# Emission factors (metric tons CO2 per MWh)
EMISSION_FACTORS = {
    "solar_pv": 0.0,
    "onshore_wind": 0.0,
    "offshore_wind": 0.0,
    "natural_gas_ccgt": 0.37,
    "battery_storage": 0.0,
}

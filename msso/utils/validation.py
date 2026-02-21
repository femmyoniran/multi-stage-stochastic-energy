"""Input validation utilities for energy planning models.

Provides functions to validate assets, scenario trees, and model
parameters before optimization, catching common errors early with
descriptive messages.
"""

from typing import Dict, List, Optional, Union
import numpy as np


def validate_assets(assets: list) -> List[str]:
    """Validate a list of EnergyAsset objects.

    Checks for required attributes, valid ranges, and uniqueness
    of asset names.

    Parameters:
        assets: List of EnergyAsset objects.

    Returns:
        List of warning messages (empty if all checks pass).

    Raises:
        ValueError: If critical validation failures are found.
    """
    if not assets:
        raise ValueError("Asset list cannot be empty.")

    warnings = []
    names = set()

    for asset in assets:
        # Required attributes
        required_attrs = [
            "name", "capital_cost", "fixed_om", "variable_om",
            "capacity_factor", "fuel_cost", "is_renewable",
            "max_capacity", "lifetime", "emission_rate",
        ]
        for attr in required_attrs:
            if not hasattr(asset, attr):
                raise ValueError(f"Asset '{getattr(asset, 'name', '?')}' missing attribute: {attr}")

        # Name uniqueness
        if asset.name in names:
            raise ValueError(f"Duplicate asset name: '{asset.name}'")
        names.add(asset.name)

        # Value range checks
        if asset.capital_cost < 0:
            raise ValueError(f"Asset '{asset.name}': capital_cost must be non-negative.")
        if not 0 <= asset.capacity_factor <= 1:
            warnings.append(
                f"Asset '{asset.name}': capacity_factor {asset.capacity_factor} "
                f"outside [0, 1] range."
            )
        if asset.fuel_cost < 0:
            raise ValueError(f"Asset '{asset.name}': fuel_cost must be non-negative.")
        if asset.lifetime <= 0:
            raise ValueError(f"Asset '{asset.name}': lifetime must be positive.")
        if asset.max_capacity <= 0:
            warnings.append(
                f"Asset '{asset.name}': max_capacity is {asset.max_capacity}. "
                f"No investment will be possible."
            )

    # Check for at least one dispatchable or storage asset
    has_dispatchable = any(
        a.capacity_factor >= 0.5 or a.fuel_cost > 0 for a in assets
    )
    if not has_dispatchable:
        warnings.append(
            "No dispatchable or high-CF asset in the portfolio. "
            "Demand satisfaction may require large overcapacity."
        )

    return warnings


def validate_scenario_tree(tree) -> List[str]:
    """Validate a scenario tree structure.

    Checks tree integrity: node connectivity, probability consistency,
    and stage assignments.

    Parameters:
        tree: ScenarioTree instance.

    Returns:
        List of warning messages (empty if valid).

    Raises:
        ValueError: If critical structural problems are found.
    """
    warnings = []

    if not tree.nodes:
        raise ValueError("Scenario tree has no nodes. Call build() first.")

    # Check root
    root_nodes = [n for n in tree.nodes.values() if n.parent_id is None]
    if len(root_nodes) != 1:
        raise ValueError(f"Expected 1 root node, found {len(root_nodes)}.")
    if root_nodes[0].node_id != 0:
        warnings.append("Root node does not have ID 0.")

    # Check parent-child consistency
    for nid, node in tree.nodes.items():
        if node.parent_id is not None:
            if node.parent_id not in tree.nodes:
                raise ValueError(
                    f"Node {nid}: parent_id {node.parent_id} does not exist."
                )
            parent = tree.nodes[node.parent_id]
            if nid not in parent.children_ids:
                raise ValueError(
                    f"Node {nid} claims parent {node.parent_id}, but parent "
                    f"does not list {nid} as a child."
                )
            if node.stage != parent.stage + 1:
                raise ValueError(
                    f"Node {nid} at stage {node.stage}, but parent "
                    f"{node.parent_id} at stage {parent.stage}."
                )

    # Check probability consistency
    leaf_probs = tree.get_scenario_probabilities()
    prob_sum = leaf_probs.sum()
    if not np.isclose(prob_sum, 1.0, atol=1e-6):
        warnings.append(
            f"Leaf probabilities sum to {prob_sum:.6f}, expected 1.0."
        )

    if np.any(leaf_probs < 0):
        raise ValueError("Negative probability found in leaf nodes.")

    return warnings


def validate_parameters(
    params: Dict,
    n_stages: int,
    asset_names: List[str],
) -> List[str]:
    """Validate global optimization parameters.

    Parameters:
        params: Global parameter dictionary.
        n_stages: Number of planning stages.
        asset_names: List of asset name strings.

    Returns:
        List of warning messages (empty if valid).

    Raises:
        ValueError: If critical parameter errors are found.
    """
    warnings = []

    # Risk parameters
    risk_aversion = params.get("risk_aversion", 0.5)
    if not 0 <= risk_aversion <= 1:
        raise ValueError(f"risk_aversion must be in [0, 1], got {risk_aversion}.")

    cvar_alpha = params.get("cvar_alpha", 0.95)
    if not 0 < cvar_alpha < 1:
        raise ValueError(f"cvar_alpha must be in (0, 1), got {cvar_alpha}.")

    # Discount rate
    discount_rate = params.get("discount_rate", 0.05)
    if discount_rate < 0:
        warnings.append(f"Negative discount rate ({discount_rate}). Unusual but valid.")
    if discount_rate > 0.20:
        warnings.append(f"Very high discount rate ({discount_rate}). Check units (should be decimal, not %).")

    # Stage duration
    stage_duration = params.get("stage_duration", 5)
    if stage_duration <= 0:
        raise ValueError(f"stage_duration must be positive, got {stage_duration}.")

    # Budget
    budget = params.get("budget_per_stage", float("inf"))
    if isinstance(budget, dict):
        for stage, b in budget.items():
            if b < 0:
                raise ValueError(f"Negative budget at stage {stage}: {b}.")
    elif budget < 0:
        raise ValueError(f"Negative budget_per_stage: {budget}.")

    # RPS targets
    rps = params.get("rps_targets", {})
    if isinstance(rps, list):
        rps = {i: v for i, v in enumerate(rps)}
    for stage, target in rps.items():
        if not 0 <= target <= 1:
            warnings.append(
                f"RPS target at stage {stage} is {target}. Expected value in [0, 1]."
            )

    # Initial capacity
    initial = params.get("initial_capacity", {})
    for name, cap in initial.items():
        if name not in asset_names:
            warnings.append(f"Initial capacity specified for unknown asset '{name}'.")
        if cap < 0:
            raise ValueError(f"Negative initial capacity for '{name}': {cap}.")

    return warnings


def validate_node_params(
    node_params: Dict[int, Dict],
    tree,
    asset_names: List[str],
) -> List[str]:
    """Validate node-level scenario data.

    Parameters:
        node_params: Dictionary mapping node_id -> data dict.
        tree: ScenarioTree instance.
        asset_names: List of asset name strings.

    Returns:
        List of warning messages.

    Raises:
        ValueError: If critical data problems are found.
    """
    warnings = []

    for node_id in tree.nodes:
        if node_id not in node_params:
            raise ValueError(f"Missing data for node {node_id}.")

        data = node_params[node_id]

        if "demand" not in data:
            warnings.append(f"Node {node_id}: no demand value specified.")

        for a_name in asset_names:
            if a_name not in data:
                raise ValueError(f"Node {node_id}: missing data for asset '{a_name}'.")
            asset_data = data[a_name]
            required_keys = ["capital_cost", "fixed_om", "variable_om",
                             "capacity_factor", "fuel_cost"]
            for key in required_keys:
                if key not in asset_data:
                    raise ValueError(
                        f"Node {node_id}, asset '{a_name}': missing key '{key}'."
                    )

    return warnings

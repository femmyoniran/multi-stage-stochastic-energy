"""Visualization functions for energy portfolio optimization results.

Provides publication-quality plots for scenario trees, investment plans,
generation mixes, efficient frontiers, and cost distributions.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from typing import Optional, Dict, List

# Color palette for energy assets
ASSET_COLORS = {
    "solar_pv": "#F4A300",
    "onshore_wind": "#2E86AB",
    "offshore_wind": "#1B4965",
    "natural_gas_ccgt": "#A23B72",
    "battery_storage": "#3BB273",
}

ASSET_LABELS = {
    "solar_pv": "Solar PV",
    "onshore_wind": "Onshore Wind",
    "offshore_wind": "Offshore Wind",
    "natural_gas_ccgt": "Natural Gas CCGT",
    "battery_storage": "Battery Storage",
}


def _get_color(asset_name: str) -> str:
    """Return the color for an asset, with fallback."""
    return ASSET_COLORS.get(asset_name, "#888888")


def _get_label(asset_name: str) -> str:
    """Return the display label for an asset."""
    return ASSET_LABELS.get(asset_name, asset_name.replace("_", " ").title())


def plot_scenario_tree(
    tree,
    param_name: Optional[str] = None,
    figsize: tuple = (12, 6),
    title: str = "Scenario Tree Structure",
    ax: Optional[plt.Axes] = None,
) -> plt.Figure:
    """Plot the scenario tree structure.

    Draws nodes and edges of the tree, optionally color-coding by a
    specific parameter value stored in node data.

    Parameters:
        tree: ScenarioTree instance.
        param_name: If set, color-code nodes by this data parameter.
        figsize: Figure size in inches.
        title: Plot title.
        ax: Optional axes to draw on.

    Returns:
        Matplotlib Figure.
    """
    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=figsize)
    else:
        fig = ax.figure

    # Position nodes
    positions = {}
    for stage in range(tree.n_stages):
        nodes = tree.get_nodes_at_stage(stage)
        n = len(nodes)
        for i, node in enumerate(nodes):
            x = stage
            y = (i - (n - 1) / 2) * (1.0 / max(n, 1))
            positions[node.node_id] = (x, y)

    # Draw edges
    for nid, node in tree.nodes.items():
        if node.parent_id is not None:
            x0, y0 = positions[node.parent_id]
            x1, y1 = positions[nid]
            ax.plot([x0, x1], [y0, y1], color="#cccccc", linewidth=0.5, zorder=1)

    # Draw nodes
    if param_name and any(param_name in n.data for n in tree.nodes.values()):
        values = [
            tree.nodes[nid].data.get(param_name, 0) for nid in sorted(positions.keys())
        ]
        vmin, vmax = min(values), max(values)
        if vmin == vmax:
            vmax = vmin + 1

        for nid in sorted(positions.keys()):
            x, y = positions[nid]
            val = tree.nodes[nid].data.get(param_name, 0)
            color_val = (val - vmin) / (vmax - vmin)
            color = plt.cm.viridis(color_val)
            ax.scatter(x, y, c=[color], s=20, zorder=2, edgecolors="black", linewidths=0.3)

        sm = plt.cm.ScalarMappable(
            cmap=plt.cm.viridis, norm=plt.Normalize(vmin=vmin, vmax=vmax)
        )
        sm.set_array([])
        plt.colorbar(sm, ax=ax, label=param_name)
    else:
        xs = [positions[nid][0] for nid in sorted(positions.keys())]
        ys = [positions[nid][1] for nid in sorted(positions.keys())]
        ax.scatter(xs, ys, c="#2E86AB", s=20, zorder=2, edgecolors="black", linewidths=0.3)

    ax.set_xlabel("Stage")
    ax.set_ylabel("")
    ax.set_title(title)
    ax.set_xticks(range(tree.n_stages))
    ax.set_xticklabels([f"Stage {i}" for i in range(tree.n_stages)])
    ax.set_yticks([])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)

    fig.tight_layout()
    return fig


def plot_investment_plan(
    result,
    stage_labels: Optional[List[str]] = None,
    figsize: tuple = (10, 6),
    title: str = "Investment Plan by Stage",
    ax: Optional[plt.Axes] = None,
) -> plt.Figure:
    """Plot stacked bar chart of investment decisions by stage.

    Parameters:
        result: OptimizationResult instance.
        stage_labels: Custom labels for each stage.
        figsize: Figure size.
        title: Plot title.
        ax: Optional axes.

    Returns:
        Matplotlib Figure.
    """
    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=figsize)
    else:
        fig = ax.figure

    df = result.investment_plan
    if df.empty:
        ax.text(0.5, 0.5, "No solution available", ha="center", va="center",
                transform=ax.transAxes)
        return fig

    stages = df.columns.tolist()
    assets = df.index.tolist()
    n_stages = len(stages)

    if stage_labels is None:
        stage_labels = stages

    x = np.arange(n_stages)
    width = 0.6
    bottom = np.zeros(n_stages)

    for asset in assets:
        values = df.loc[asset].values
        color = _get_color(asset)
        label = _get_label(asset)
        ax.bar(x, values, width, bottom=bottom, label=label, color=color)
        bottom += values

    ax.set_xlabel("Planning Stage")
    ax.set_ylabel("New Capacity (MW)")
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels(stage_labels)
    ax.legend(loc="upper left", framealpha=0.9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    return fig


def plot_generation_mix(
    result,
    stage_labels: Optional[List[str]] = None,
    figsize: tuple = (10, 6),
    title: str = "Generation Mix by Stage",
    units: str = "TWh",
    ax: Optional[plt.Axes] = None,
) -> plt.Figure:
    """Plot stacked bar chart of generation mix by stage.

    Parameters:
        result: OptimizationResult instance.
        stage_labels: Custom labels for each stage.
        figsize: Figure size.
        title: Plot title.
        units: Energy units for display ("MWh", "GWh", or "TWh").
        ax: Optional axes.

    Returns:
        Matplotlib Figure.
    """
    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=figsize)
    else:
        fig = ax.figure

    df = result.generation_mix.copy()
    if df.empty:
        ax.text(0.5, 0.5, "No solution available", ha="center", va="center",
                transform=ax.transAxes)
        return fig

    # Unit conversion
    divisor = {"MWh": 1, "GWh": 1e3, "TWh": 1e6}.get(units, 1e6)
    df = df / divisor

    stages = df.columns.tolist()
    assets = df.index.tolist()
    n_stages = len(stages)

    if stage_labels is None:
        stage_labels = stages

    x = np.arange(n_stages)
    width = 0.6
    bottom = np.zeros(n_stages)

    for asset in assets:
        values = df.loc[asset].values
        color = _get_color(asset)
        label = _get_label(asset)
        ax.bar(x, values, width, bottom=bottom, label=label, color=color)
        bottom += values

    ax.set_xlabel("Planning Stage")
    ax.set_ylabel(f"Generation ({units})")
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels(stage_labels)
    ax.legend(loc="upper left", framealpha=0.9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    return fig


def plot_capacity_evolution(
    result,
    stage_labels: Optional[List[str]] = None,
    figsize: tuple = (10, 6),
    title: str = "Cumulative Installed Capacity",
    ax: Optional[plt.Axes] = None,
) -> plt.Figure:
    """Plot cumulative capacity evolution as a stacked area chart.

    Parameters:
        result: OptimizationResult instance.
        stage_labels: Custom labels for each stage.
        figsize: Figure size.
        title: Plot title.
        ax: Optional axes.

    Returns:
        Matplotlib Figure.
    """
    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=figsize)
    else:
        fig = ax.figure

    df = result.capacity_plan
    if df.empty:
        return fig

    stages = df.columns.tolist()
    assets = df.index.tolist()
    n_stages = len(stages)
    x = np.arange(n_stages)

    if stage_labels is None:
        stage_labels = stages

    cumulative = np.zeros(n_stages)
    for asset in assets:
        values = df.loc[asset].values
        color = _get_color(asset)
        label = _get_label(asset)
        ax.fill_between(x, cumulative, cumulative + values, label=label,
                        color=color, alpha=0.8)
        cumulative += values

    ax.set_xlabel("Planning Stage")
    ax.set_ylabel("Installed Capacity (MW)")
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels(stage_labels)
    ax.legend(loc="upper left", framealpha=0.9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    return fig


def plot_efficient_frontier(
    frontier_df: pd.DataFrame,
    figsize: tuple = (10, 6),
    title: str = "Mean-CVaR Efficient Frontier",
    ax: Optional[plt.Axes] = None,
) -> plt.Figure:
    """Plot the mean-CVaR efficient frontier.

    Parameters:
        frontier_df: DataFrame from PortfolioOptimizer.compute_efficient_frontier()
            with columns: risk_aversion, expected_cost, cvar.
        figsize: Figure size.
        title: Plot title.
        ax: Optional axes.

    Returns:
        Matplotlib Figure.
    """
    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=figsize)
    else:
        fig = ax.figure

    x = frontier_df["expected_cost"] / 1e9  # Convert to $B
    y = frontier_df["cvar"] / 1e9

    ax.plot(x, y, "o-", color="#2E86AB", linewidth=2, markersize=6)

    # Annotate risk aversion values
    for i, row in frontier_df.iterrows():
        if i % max(1, len(frontier_df) // 5) == 0 or i == len(frontier_df) - 1:
            ax.annotate(
                f"$\\lambda$={row['risk_aversion']:.1f}",
                (row["expected_cost"] / 1e9, row["cvar"] / 1e9),
                textcoords="offset points",
                xytext=(8, 5),
                fontsize=8,
            )

    ax.set_xlabel("Expected Cost ($B)")
    ax.set_ylabel("CVaR ($B)")
    ax.set_title(title)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    return fig


def plot_cost_distribution(
    result,
    n_bins: int = 30,
    figsize: tuple = (10, 6),
    title: str = "Scenario Cost Distribution",
    ax: Optional[plt.Axes] = None,
) -> plt.Figure:
    """Plot the distribution of scenario costs with VaR and CVaR markers.

    Parameters:
        result: OptimizationResult instance.
        n_bins: Number of histogram bins.
        figsize: Figure size.
        title: Plot title.
        ax: Optional axes.

    Returns:
        Matplotlib Figure.
    """
    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=figsize)
    else:
        fig = ax.figure

    costs = result.scenario_costs / 1e9  # Convert to $B
    var_val = result.var / 1e9
    cvar_val = result.cvar / 1e9
    expected = result.expected_cost / 1e9

    ax.hist(costs, bins=n_bins, color="#2E86AB", alpha=0.7, edgecolor="white",
            density=True)

    ax.axvline(expected, color="#3BB273", linewidth=2, linestyle="-",
               label=f"Expected = ${expected:.2f}B")
    ax.axvline(var_val, color="#F4A300", linewidth=2, linestyle="--",
               label=f"VaR = ${var_val:.2f}B")
    ax.axvline(cvar_val, color="#A23B72", linewidth=2, linestyle="--",
               label=f"CVaR = ${cvar_val:.2f}B")

    ax.set_xlabel("Total System Cost ($B)")
    ax.set_ylabel("Density")
    ax.set_title(title)
    ax.legend(framealpha=0.9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    return fig

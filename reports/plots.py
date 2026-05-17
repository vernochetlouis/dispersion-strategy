"""
Visualisation et diagnostic plots.

Tous les graphiques exigés par le cahier des charges.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from typing import Dict, List, Optional
from pathlib import Path

from backtest.performance import compute_rolling_sharpe, compute_regime_performance

# Style
plt.style.use("seaborn-v0_8-whitegrid")
COLORS = {
    "main": "#1f77b4",
    "no_regime": "#ff7f0e",
    "simple": "#2ca02c",
    "buy_hold": "#d62728",
    "calm": "#2ecc71",
    "elevated": "#f39c12",
    "stress": "#e74c3c",
    "crisis": "#8e44ad",
}
FIG_DIR = Path("reports/figures")


def setup_output_dir():
    FIG_DIR.mkdir(parents=True, exist_ok=True)


def _save(fig, name: str):
    setup_output_dir()
    fig.savefig(FIG_DIR / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_equity_curves(results: Dict, save: bool = True):
    """Equity curves comparatives de toutes les stratégies."""
    fig, ax = plt.subplots(figsize=(14, 7))

    color_map = {"main": COLORS["main"], "no_regime": COLORS["no_regime"],
                 "simple": COLORS["simple"], "buy_hold": COLORS["buy_hold"]}

    for key, res in results.items():
        color = color_map.get(key, "gray")
        lw = 2.5 if key == "main" else 1.5
        ax.plot(res.equity.index, res.equity.values, label=res.name,
                color=color, linewidth=lw, alpha=0.9)

    ax.set_title("Equity Curves — Strategy Comparison", fontsize=14, fontweight="bold")
    ax.set_ylabel("Equity (starting at 1.0)")
    ax.set_xlabel("")
    ax.legend(loc="upper left", fontsize=10)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.grid(True, alpha=0.3)

    if save:
        _save(fig, "equity_curves")
    return fig


def plot_drawdowns(results: Dict, save: bool = True):
    """Drawdown curves comparatives."""
    fig, ax = plt.subplots(figsize=(14, 5))

    color_map = {"main": COLORS["main"], "no_regime": COLORS["no_regime"],
                 "simple": COLORS["simple"], "buy_hold": COLORS["buy_hold"]}

    for key, res in results.items():
        color = color_map.get(key, "gray")
        lw = 2 if key == "main" else 1
        ax.fill_between(res.drawdown.index, res.drawdown.values, 0,
                        alpha=0.15 if key != "main" else 0.3, color=color)
        ax.plot(res.drawdown.index, res.drawdown.values,
                label=res.name, color=color, linewidth=lw)

    ax.set_title("Drawdown Comparison", fontsize=14, fontweight="bold")
    ax.set_ylabel("Drawdown (%)")
    ax.legend(loc="lower left", fontsize=10)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    ax.grid(True, alpha=0.3)

    if save:
        _save(fig, "drawdowns")
    return fig


def plot_signal_diagnostics(diagnostics: pd.DataFrame, save: bool = True):
    """Signal time series avec régimes."""
    fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=True)

    # 1. Signal z-score
    ax = axes[0]
    sig = diagnostics["signal_zscore"]
    ax.plot(sig.index, sig.values, color=COLORS["main"], linewidth=0.8, alpha=0.8)
    ax.axhline(0.75, color="green", linestyle="--", alpha=0.5, label="Entry long disp")
    ax.axhline(-0.75, color="red", linestyle="--", alpha=0.5, label="Entry short disp")
    ax.axhline(0, color="gray", linestyle="-", alpha=0.3)
    ax.set_title("Signal Z-Score (Correlation Premium)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Z-Score")
    ax.legend(fontsize=9)

    # 2. Raw premium
    ax = axes[1]
    prem = diagnostics["premium_raw"]
    ax.plot(prem.index, prem.values, color="darkorange", linewidth=0.8)
    ax.axhline(0, color="gray", linestyle="-", alpha=0.3)
    ax.set_title("Raw Correlation Risk Premium (Implied - Forecast Realized)", fontsize=12)
    ax.set_ylabel("Premium")

    # 3. Position
    ax = axes[2]
    pos = diagnostics["position"]
    ax.fill_between(pos.index, pos.values, 0, alpha=0.4, color=COLORS["main"])
    ax.set_title("Position (scaled by regime)", fontsize=12)
    ax.set_ylabel("Position")
    ax.set_ylim(-1.5, 1.5)

    plt.tight_layout()
    if save:
        _save(fig, "signal_diagnostics")
    return fig


def plot_regime_analysis(regime_series: pd.Series, returns: pd.Series, save: bool = True):
    """Analyse par régime : distribution des returns et temps passé."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    common = returns.dropna().index.intersection(regime_series.index)
    ret = returns.loc[common]
    reg = regime_series.loc[common]

    # 1. Distribution des returns par régime
    ax = axes[0]
    for regime in ["calm", "elevated", "stress", "crisis"]:
        mask = reg == regime
        r = ret[mask]
        if len(r) > 5:
            ax.hist(r, bins=50, alpha=0.5, label=regime, color=COLORS.get(regime, "gray"),
                    density=True)
    ax.set_title("Return Distribution by Regime", fontsize=11, fontweight="bold")
    ax.set_xlabel("Daily Return")
    ax.legend()

    # 2. Temps passé dans chaque régime
    ax = axes[1]
    counts = reg.value_counts(normalize=True)
    regime_order = ["calm", "elevated", "stress", "crisis"]
    counts = counts.reindex(regime_order).dropna()
    colors = [COLORS.get(r, "gray") for r in counts.index]
    ax.bar(counts.index, counts.values, color=colors)
    ax.set_title("Time Spent in Each Regime", fontsize=11, fontweight="bold")
    ax.set_ylabel("Fraction of Time")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))

    # 3. Sharpe par régime
    ax = axes[2]
    perf = compute_regime_performance(ret, reg)
    if "sharpe" in perf.columns:
        regime_order_available = [r for r in regime_order if r in perf.index]
        sharpes = perf.loc[regime_order_available, "sharpe"]
        colors = [COLORS.get(r, "gray") for r in sharpes.index]
        bars = ax.bar(sharpes.index, sharpes.values, color=colors)
        ax.axhline(0, color="gray", linestyle="-", alpha=0.3)
        ax.set_title("Sharpe Ratio by Regime", fontsize=11, fontweight="bold")
        ax.set_ylabel("Sharpe Ratio")

    plt.tight_layout()
    if save:
        _save(fig, "regime_analysis")
    return fig


def plot_implied_vs_realized(
    implied_corr: pd.Series,
    realized_corr: pd.Series,
    save: bool = True,
):
    """Corrélation implicite vs réalisée — le coeur du signal."""
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    common = implied_corr.dropna().index.intersection(realized_corr.dropna().index)
    impl = implied_corr.loc[common]
    real = realized_corr.loc[common]
    premium = impl - real

    # 1. Levels
    ax = axes[0]
    ax.plot(impl.index, impl.values, label="Implied Correlation (proxy)",
            color=COLORS["main"], linewidth=1)
    ax.plot(real.index, real.values, label="Realized Correlation (21d)",
            color=COLORS["no_regime"], linewidth=1)
    ax.fill_between(impl.index, impl.values, real.values,
                    where=impl.values > real.values, alpha=0.2, color="green",
                    label="Premium > 0 (long disp)")
    ax.fill_between(impl.index, impl.values, real.values,
                    where=impl.values <= real.values, alpha=0.2, color="red",
                    label="Premium < 0 (short disp)")
    ax.set_title("Implied vs Realized Correlation", fontsize=12, fontweight="bold")
    ax.set_ylabel("Correlation")
    ax.legend(fontsize=9)

    # 2. Premium
    ax = axes[1]
    ax.plot(premium.index, premium.values, color="purple", linewidth=0.8)
    ax.fill_between(premium.index, premium.values, 0,
                    where=premium.values > 0, alpha=0.3, color="green")
    ax.fill_between(premium.index, premium.values, 0,
                    where=premium.values <= 0, alpha=0.3, color="red")
    ax.axhline(0, color="gray", linestyle="-", alpha=0.5)
    ax.set_title("Correlation Risk Premium (Implied - Realized)", fontsize=12)
    ax.set_ylabel("Premium")

    plt.tight_layout()
    if save:
        _save(fig, "implied_vs_realized")
    return fig


def plot_rolling_sharpe(results: Dict, window: int = 252, save: bool = True):
    """Rolling Sharpe ratio."""
    fig, ax = plt.subplots(figsize=(14, 5))

    color_map = {"main": COLORS["main"], "no_regime": COLORS["no_regime"],
                 "simple": COLORS["simple"], "buy_hold": COLORS["buy_hold"]}

    for key, res in results.items():
        rs = compute_rolling_sharpe(res.returns, window)
        color = color_map.get(key, "gray")
        lw = 2 if key == "main" else 1
        ax.plot(rs.index, rs.values, label=res.name, color=color, linewidth=lw)

    ax.axhline(0, color="gray", linestyle="-", alpha=0.3)
    ax.axhline(1, color="green", linestyle="--", alpha=0.3, label="Sharpe = 1")
    ax.set_title(f"Rolling Sharpe Ratio ({window}d)", fontsize=14, fontweight="bold")
    ax.set_ylabel("Sharpe Ratio")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    if save:
        _save(fig, "rolling_sharpe")
    return fig


def plot_trade_distribution(trades: list, save: bool = True):
    """Distribution des P&L par trade."""
    if not trades:
        return None

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    pnls = [t.pnl for t in trades]
    holdings = [t.holding_days for t in trades]
    regimes = [t.regime_at_entry for t in trades]

    # 1. P&L distribution
    ax = axes[0]
    ax.hist(pnls, bins=30, color=COLORS["main"], alpha=0.7, edgecolor="white")
    ax.axvline(0, color="red", linestyle="--", alpha=0.5)
    ax.axvline(np.mean(pnls), color="green", linestyle="--", alpha=0.7,
               label=f"Mean: {np.mean(pnls):.4f}")
    ax.set_title("Trade P&L Distribution", fontsize=11, fontweight="bold")
    ax.set_xlabel("P&L")
    ax.legend()

    # 2. Holding period distribution
    ax = axes[1]
    ax.hist(holdings, bins=20, color="steelblue", alpha=0.7, edgecolor="white")
    ax.set_title("Holding Period Distribution", fontsize=11, fontweight="bold")
    ax.set_xlabel("Days")

    # 3. P&L by entry regime
    ax = axes[2]
    regime_pnls = {}
    for t in trades:
        if t.regime_at_entry not in regime_pnls:
            regime_pnls[t.regime_at_entry] = []
        regime_pnls[t.regime_at_entry].append(t.pnl)

    regimes_sorted = ["calm", "elevated", "stress", "crisis"]
    data = [regime_pnls.get(r, [0]) for r in regimes_sorted if r in regime_pnls]
    labels = [r for r in regimes_sorted if r in regime_pnls]
    colors = [COLORS.get(r, "gray") for r in labels]

    bp = ax.boxplot(data, labels=labels, patch_artist=True)
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.5)
    ax.axhline(0, color="gray", linestyle="-", alpha=0.3)
    ax.set_title("Trade P&L by Entry Regime", fontsize=11, fontweight="bold")
    ax.set_ylabel("P&L")

    plt.tight_layout()
    if save:
        _save(fig, "trade_distribution")
    return fig


def plot_exposure_diagnostics(
    positions: pd.Series,
    leverage: Optional[pd.Series] = None,
    save: bool = True,
):
    """Diagnostics d'exposition."""
    n_plots = 2 if leverage is not None else 1
    fig, axes = plt.subplots(n_plots, 1, figsize=(14, 4 * n_plots), sharex=True)
    if n_plots == 1:
        axes = [axes]

    # 1. Gross exposure over time
    ax = axes[0]
    ax.fill_between(positions.index, positions.abs().values, 0,
                    alpha=0.4, color=COLORS["main"])
    ax.set_title("Gross Exposure Over Time", fontsize=12, fontweight="bold")
    ax.set_ylabel("Exposure")

    # 2. Leverage
    if leverage is not None and n_plots > 1:
        ax = axes[1]
        ax.plot(leverage.index, leverage.values, color="darkred", linewidth=1)
        ax.set_title("Vol-Target Leverage", fontsize=12)
        ax.set_ylabel("Leverage")

    plt.tight_layout()
    if save:
        _save(fig, "exposure_diagnostics")
    return fig


def plot_stress_episodes(
    returns: pd.Series,
    equity: pd.Series,
    crisis_periods: Optional[Dict] = None,
    save: bool = True,
):
    """Zoom sur les épisodes de stress."""
    if crisis_periods is None:
        crisis_periods = {
            "GFC": ("2008-09-01", "2009-03-31"),
            "COVID": ("2020-02-15", "2020-04-30"),
            "Volmageddon": ("2018-01-29", "2018-03-31"),
        }

    n_crises = len(crisis_periods)
    fig, axes = plt.subplots(1, n_crises, figsize=(5 * n_crises, 4))
    if n_crises == 1:
        axes = [axes]

    for ax, (name, (start, end)) in zip(axes, crisis_periods.items()):
        mask = (equity.index >= start) & (equity.index <= end)
        eq = equity[mask]
        if len(eq) > 1:
            eq_norm = eq / eq.iloc[0]
            ax.plot(eq_norm.index, eq_norm.values, color=COLORS["crisis"], linewidth=2)
            ax.axhline(1.0, color="gray", linestyle="--", alpha=0.3)
            total_ret = eq_norm.iloc[-1] - 1
            ax.set_title(f"{name}\n({total_ret:+.1%})", fontsize=11, fontweight="bold")
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%y"))
        else:
            ax.set_title(f"{name}\n(no data)")

    plt.tight_layout()
    if save:
        _save(fig, "stress_episodes")
    return fig


def generate_all_plots(results: Dict, diagnostics: pd.DataFrame,
                       implied_corr: pd.Series, realized_corr: pd.Series,
                       trades: list, save: bool = True) -> List[plt.Figure]:
    """Génère tous les plots requis."""
    figs = []

    figs.append(plot_equity_curves(results, save))
    figs.append(plot_drawdowns(results, save))
    figs.append(plot_rolling_sharpe(results, save=save))

    if not diagnostics.empty:
        figs.append(plot_signal_diagnostics(diagnostics, save))

    figs.append(plot_implied_vs_realized(implied_corr, realized_corr, save))

    main = results.get("main")
    if main and main.regime_series is not None:
        figs.append(plot_regime_analysis(main.regime_series, main.returns, save))

    if trades:
        fig = plot_trade_distribution(trades, save)
        if fig:
            figs.append(fig)

    if main:
        figs.append(plot_exposure_diagnostics(main.positions, save=save))
        figs.append(plot_stress_episodes(main.returns, main.equity, save=save))

    return figs

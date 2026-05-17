"""
Performance metrics and analytics.

Toutes les métriques exigées par le cahier des charges + extras.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional
from config.settings import ANNUALIZATION_FACTOR


def compute_all_metrics(
    returns: pd.Series,
    positions: pd.Series,
    trades: Optional[list] = None,
    regime_series: Optional[pd.Series] = None,
    risk_free_rate: float = 0.0,
) -> Dict[str, float]:
    """
    Calcule toutes les métriques de performance obligatoires.

    Returns
    -------
    dict avec toutes les métriques nommées.
    """
    returns = returns.dropna()
    if len(returns) < 10:
        return {"error": "insufficient data"}

    n_years = len(returns) / ANNUALIZATION_FACTOR

    # --- Returns ---
    total_return = (1 + returns).prod() - 1
    ann_return = (1 + total_return) ** (1 / n_years) - 1 if n_years > 0 else 0
    ann_vol = returns.std() * np.sqrt(ANNUALIZATION_FACTOR)

    # --- Risk-adjusted ---
    excess = returns - risk_free_rate / ANNUALIZATION_FACTOR
    sharpe = (excess.mean() / excess.std() * np.sqrt(ANNUALIZATION_FACTOR)) if excess.std() > 0 else 0

    downside = returns[returns < 0]
    downside_vol = downside.std() * np.sqrt(ANNUALIZATION_FACTOR) if len(downside) > 0 else 1e-10
    sortino = ann_return / downside_vol if downside_vol > 0 else 0

    # --- Drawdown ---
    equity = (1 + returns).cumprod()
    hwm = equity.expanding().max()
    drawdown = (equity - hwm) / hwm
    max_dd = drawdown.min()
    calmar = ann_return / abs(max_dd) if max_dd != 0 else 0

    # Drawdown duration
    is_dd = drawdown < -0.001
    if is_dd.any():
        dd_groups = (~is_dd).cumsum()
        dd_durations = is_dd.groupby(dd_groups).sum()
        max_dd_duration = int(dd_durations.max())
        avg_dd_duration = float(dd_durations[dd_durations > 0].mean()) if (dd_durations > 0).any() else 0
    else:
        max_dd_duration = 0
        avg_dd_duration = 0

    # --- Trade stats ---
    if trades:
        pnls = [t.pnl for t in trades]
        wins = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p <= 0]
        hit_ratio = len(wins) / len(pnls) if pnls else 0
        profit_factor = sum(wins) / abs(sum(losses)) if losses and sum(losses) != 0 else np.inf
        avg_win = np.mean(wins) if wins else 0
        avg_loss = np.mean(losses) if losses else 0
        avg_holding = np.mean([t.holding_days for t in trades])
        n_trades = len(trades)
    else:
        # Estimate from positions
        position_changes = (positions.diff().abs() > 0.01)
        n_trades = position_changes.sum() // 2  # entrée + sortie
        hit_ratio = (returns > 0).mean()
        profit_factor = returns[returns > 0].sum() / abs(returns[returns < 0].sum()) if (returns < 0).any() else np.inf
        avg_win = returns[returns > 0].mean() if (returns > 0).any() else 0
        avg_loss = returns[returns < 0].mean() if (returns < 0).any() else 0
        avg_holding = 0
        n_trades = int(n_trades)

    # --- Turnover ---
    turnover = positions.diff().abs().mean() * ANNUALIZATION_FACTOR

    # --- Distribution ---
    skew = returns.skew()
    kurt = returns.kurtosis()

    # --- Tail behavior ---
    var_95 = returns.quantile(0.05)
    var_99 = returns.quantile(0.01)
    cvar_95 = returns[returns <= var_95].mean() if (returns <= var_95).any() else var_95
    cvar_99 = returns[returns <= var_99].mean() if (returns <= var_99).any() else var_99

    # --- Best / Worst ---
    best_day = returns.max()
    worst_day = returns.min()
    best_month = returns.resample("M").sum().max() if len(returns) > 21 else returns.max()
    worst_month = returns.resample("M").sum().min() if len(returns) > 21 else returns.min()

    # --- Time invested ---
    pct_invested = (positions.abs() > 0.01).mean()

    metrics = {
        "total_return": total_return,
        "annualized_return": ann_return,
        "annualized_volatility": ann_vol,
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "calmar_ratio": calmar,
        "max_drawdown": max_dd,
        "max_dd_duration_days": max_dd_duration,
        "avg_dd_duration_days": avg_dd_duration,
        "hit_ratio": hit_ratio,
        "profit_factor": profit_factor,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "n_trades": n_trades,
        "avg_holding_days": avg_holding,
        "annualized_turnover": turnover,
        "skewness": skew,
        "kurtosis": kurt,
        "var_95_daily": var_95,
        "var_99_daily": var_99,
        "cvar_95_daily": cvar_95,
        "cvar_99_daily": cvar_99,
        "best_day": best_day,
        "worst_day": worst_day,
        "best_month": best_month,
        "worst_month": worst_month,
        "pct_time_invested": pct_invested,
        "n_years": n_years,
    }

    return metrics


def compute_regime_performance(
    returns: pd.Series,
    regime_series: pd.Series,
) -> pd.DataFrame:
    """
    Performance breakdown par régime de marché.
    """
    common = returns.dropna().index.intersection(regime_series.index)
    ret = returns.loc[common]
    reg = regime_series.loc[common]

    results = []
    for regime in reg.unique():
        mask = reg == regime
        r = ret[mask]
        if len(r) < 5:
            continue

        ann_ret = r.mean() * ANNUALIZATION_FACTOR
        ann_vol = r.std() * np.sqrt(ANNUALIZATION_FACTOR)
        sharpe = ann_ret / ann_vol if ann_vol > 0 else 0
        hit = (r > 0).mean()
        n_days = len(r)
        pct_time = n_days / len(ret)

        results.append({
            "regime": regime,
            "ann_return": ann_ret,
            "ann_vol": ann_vol,
            "sharpe": sharpe,
            "hit_ratio": hit,
            "n_days": n_days,
            "pct_time": pct_time,
            "worst_day": r.min(),
            "best_day": r.max(),
        })

    return pd.DataFrame(results).set_index("regime")


def compute_crisis_performance(
    returns: pd.Series,
    crisis_periods: Optional[Dict[str, tuple]] = None,
) -> pd.DataFrame:
    """
    Performance pendant les périodes de crise connues.
    """
    if crisis_periods is None:
        crisis_periods = {
            "GFC (2008)": ("2008-09-01", "2009-03-31"),
            "Euro Crisis (2011)": ("2011-07-01", "2011-12-31"),
            "China Deval (2015)": ("2015-08-01", "2015-10-31"),
            "Volmageddon (2018)": ("2018-01-29", "2018-03-31"),
            "COVID (2020)": ("2020-02-15", "2020-04-30"),
            "Rate Shock (2022)": ("2022-01-01", "2022-06-30"),
        }

    results = []
    for name, (start, end) in crisis_periods.items():
        mask = (returns.index >= start) & (returns.index <= end)
        r = returns[mask]
        if len(r) < 2:
            continue

        total = (1 + r).prod() - 1
        vol = r.std() * np.sqrt(ANNUALIZATION_FACTOR)
        max_dd = compute_max_drawdown(r)

        results.append({
            "crisis": name,
            "total_return": total,
            "ann_vol": vol,
            "max_drawdown": max_dd,
            "n_days": len(r),
            "worst_day": r.min(),
        })

    return pd.DataFrame(results).set_index("crisis")


def compute_max_drawdown(returns: pd.Series) -> float:
    """Calcule le max drawdown d'une série de returns."""
    equity = (1 + returns).cumprod()
    hwm = equity.expanding().max()
    dd = (equity - hwm) / hwm
    return dd.min()


def compute_rolling_sharpe(
    returns: pd.Series,
    window: int = 252,
) -> pd.Series:
    """Sharpe ratio rolling."""
    rolling_mean = returns.rolling(window, min_periods=window // 2).mean()
    rolling_std = returns.rolling(window, min_periods=window // 2).std()
    rolling_sharpe = (rolling_mean / rolling_std) * np.sqrt(ANNUALIZATION_FACTOR)
    rolling_sharpe.name = "rolling_sharpe"
    return rolling_sharpe


def compare_strategies(
    results: Dict[str, "BacktestResult"],
) -> pd.DataFrame:
    """
    Tableau comparatif de toutes les stratégies.
    """
    comparison = {}
    for name, res in results.items():
        metrics = compute_all_metrics(
            res.returns, res.positions, res.trades, res.regime_series
        )
        comparison[res.name] = metrics

    df = pd.DataFrame(comparison).T

    # Formater pour lisibilité
    pct_cols = [
        "total_return", "annualized_return", "annualized_volatility",
        "max_drawdown", "hit_ratio", "pct_time_invested",
        "best_day", "worst_day", "best_month", "worst_month",
        "var_95_daily", "var_99_daily", "cvar_95_daily", "cvar_99_daily",
    ]
    for col in pct_cols:
        if col in df.columns:
            df[col] = df[col].apply(lambda x: f"{x:.2%}" if isinstance(x, (int, float)) else x)

    return df


def generate_trade_report(trades: list) -> pd.DataFrame:
    """
    Génère un rapport détaillé des trades.
    """
    if not trades:
        return pd.DataFrame()

    records = []
    for t in trades:
        records.append({
            "entry_date": t.entry_date,
            "exit_date": t.exit_date,
            "direction": t.direction.name if hasattr(t.direction, 'name') else str(t.direction),
            "entry_signal": t.entry_signal,
            "exit_signal": t.exit_signal,
            "entry_premium": t.entry_premium,
            "exit_reason": t.exit_reason,
            "pnl": t.pnl,
            "holding_days": t.holding_days,
            "regime_at_entry": t.regime_at_entry,
        })

    df = pd.DataFrame(records)
    if len(df) > 0:
        df["cumulative_pnl"] = df["pnl"].cumsum()
        df["win"] = df["pnl"] > 0

    return df

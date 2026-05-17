"""
Backtest engine.

=== Architecture ===

Walk-forward backtest avec recalibration périodique :

1. Pour chaque fenêtre de recalibration :
   a. Estimer le modèle HAR-RV sur [t - train_window, t]
   b. Estimer le HMM sur [t - train_window, t]
   c. Générer les forecasts et signaux sur [t, t + recalib_freq]
   d. Appliquer les règles de trading
   e. Appliquer le risk management
   f. Calculer les P&L

2. Agrégation des résultats

=== Ce que ce backtest EST ===
- Un backtest de signal : on teste si le signal de corrélation premium,
  conditionné au régime, a un pouvoir prédictif
- Les returns sont des proxy returns basés sur le mouvement du premium
- Les coûts sont des forfaits réalistes pour le trading ETF

=== Ce que ce backtest N'EST PAS ===
- Un backtest d'exécution options
- Un test de stratégie de variance swaps
- Un test avec des greeks réels
- Un test avec du vrai bid-ask d'options

La distinction est CRITIQUE. Un bon signal ≠ une bonne stratégie exécutable.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import logging

from config.settings import (
    BACKTEST_CONFIG,
    SIGNAL_CONFIG,
    PORTFOLIO_CONFIG,
    HAR_CONFIG,
    REGIME_CONFIG,
)
from models.correlation_forecast import HARCorrelationForecast, EWMACorrelationForecast
from models.regime_filter import RegimeFilter
from signals.dispersion_signal import (
    DispersionSignal,
    generate_no_regime_positions,
    generate_simple_baseline,
    TradeRecord,
)
from portfolio.exposure_engine import ExposureEngine, build_equity_curve, compute_drawdown
from risk.risk_manager import RiskManager

logger = logging.getLogger(__name__)


@dataclass
class BacktestResult:
    """Résultat complet d'un backtest."""
    name: str
    returns: pd.Series
    positions: pd.Series
    equity: pd.Series
    drawdown: pd.Series
    trades: List[TradeRecord]
    diagnostics: pd.DataFrame
    risk_overrides: list
    forecast_quality: Optional[Dict]  # métriques du forecast
    regime_series: Optional[pd.Series]


class BacktestEngine:
    """
    Moteur de backtest walk-forward.
    """

    def __init__(
        self,
        train_window: int = BACKTEST_CONFIG.train_window,
        recalibration_freq: int = BACKTEST_CONFIG.recalibration_frequency,
        test_start: str = BACKTEST_CONFIG.test_start,
    ):
        self.train_window = train_window
        self.recalibration_freq = recalibration_freq
        self.test_start = pd.Timestamp(test_start)

    def run_main_strategy(
        self,
        implied_corr: pd.Series,
        avg_corr_realized: pd.Series,
        vix: pd.Series,
        index_rv: Optional[pd.Series] = None,
    ) -> BacktestResult:
        """
        Backtest principal : stratégie avec filtre de régime.

        Pipeline :
        1. HAR-RV forecast de corrélation (walk-forward)
        2. HMM regime filter (walk-forward)
        3. Signal de dispersion (premium z-score + régime)
        4. Portfolio sizing (vol-target)
        5. Risk management (drawdown, VIX, régime)
        6. P&L net de coûts
        """
        logger.info("=== Running main strategy backtest ===")

        # --- 1. Forecast de corrélation ---
        har = HARCorrelationForecast(
            train_window=self.train_window,
            forecast_horizon=HAR_CONFIG.forecast_horizon,
        )
        forecast_result = har.fit_predict_rolling(avg_corr_realized, vix)
        forecast_corr = forecast_result.forecast

        logger.info(
            "HAR forecast — R²=%.4f, RMSE=%.4f",
            forecast_result.r_squared, forecast_result.rmse,
        )

        # --- 2. Regime filter ---
        regime_filter = RegimeFilter()
        regime_df = regime_filter.fit_predict_rolling(
            vix, avg_corr_realized, index_rv,
            recalibration_freq=self.recalibration_freq,
        )
        regime_names = regime_df["regime_name"]

        # --- 3. Signal ---
        signal_gen = DispersionSignal()
        premium, zscore = signal_gen.compute_raw_signal(implied_corr, forecast_corr)

        # Filtrer pour la période de test
        test_mask = zscore.index >= self.test_start
        zscore_test = zscore[test_mask]
        premium_test = premium.reindex(zscore_test.index)
        regime_test = regime_names.reindex(zscore_test.index).ffill()

        positions, diagnostics, trades = signal_gen.generate_positions(
            zscore_test, premium_test, regime_test,
        )

        # --- 4. Portfolio ---
        engine = ExposureEngine()
        portfolio = engine.build_portfolio_returns(positions, premium_test, regime_test)

        # --- 5. Risk management ---
        risk_mgr = RiskManager()
        vix_test = vix.reindex(portfolio["net_returns"].index).ffill()
        regime_for_risk = regime_test.reindex(portfolio["net_returns"].index).ffill()

        adj_positions, adj_returns, overrides = risk_mgr.apply_risk_controls(
            portfolio["net_returns"],
            portfolio["scaled_positions"],
            vix_test,
            regime_for_risk,
        )

        # --- 6. Equity curve ---
        equity = build_equity_curve(adj_returns)
        dd = compute_drawdown(equity)

        return BacktestResult(
            name="Main Strategy (Regime-Conditional)",
            returns=adj_returns,
            positions=adj_positions,
            equity=equity,
            drawdown=dd,
            trades=trades,
            diagnostics=diagnostics,
            risk_overrides=overrides,
            forecast_quality={
                "r_squared": forecast_result.r_squared,
                "rmse": forecast_result.rmse,
                "mae": forecast_result.mae,
                "bias": forecast_result.bias,
            },
            regime_series=regime_test,
        )

    def run_no_regime_strategy(
        self,
        implied_corr: pd.Series,
        avg_corr_realized: pd.Series,
        vix: pd.Series,
    ) -> BacktestResult:
        """
        Baseline : même stratégie SANS filtre de régime.
        Pour mesurer la valeur ajoutée du conditionnement.
        """
        logger.info("=== Running no-regime baseline ===")

        har = HARCorrelationForecast(train_window=self.train_window)
        forecast_result = har.fit_predict_rolling(avg_corr_realized, vix)
        forecast_corr = forecast_result.forecast

        signal_gen = DispersionSignal()
        premium, zscore = signal_gen.compute_raw_signal(implied_corr, forecast_corr)

        test_mask = zscore.index >= self.test_start
        zscore_test = zscore[test_mask]
        premium_test = premium.reindex(zscore_test.index)

        positions = generate_no_regime_positions(zscore_test, premium_test)

        engine = ExposureEngine()
        portfolio = engine.build_portfolio_returns(positions, premium_test)

        equity = build_equity_curve(portfolio["net_returns"])
        dd = compute_drawdown(equity)

        return BacktestResult(
            name="No Regime Filter",
            returns=portfolio["net_returns"],
            positions=portfolio["scaled_positions"],
            equity=equity,
            drawdown=dd,
            trades=[],
            diagnostics=pd.DataFrame(),
            risk_overrides=[],
            forecast_quality=None,
            regime_series=None,
        )

    def run_simple_baseline(
        self,
        implied_corr: pd.Series,
        avg_corr_realized: pd.Series,
    ) -> BacktestResult:
        """
        Baseline simple : position = sign(implied_corr - realized_corr).
        Pas de forecast, pas de régime, pas de z-score.
        """
        logger.info("=== Running simple baseline ===")

        common = implied_corr.dropna().index.intersection(avg_corr_realized.dropna().index)
        premium = implied_corr.loc[common] - avg_corr_realized.loc[common]

        test_mask = premium.index >= self.test_start
        premium_test = premium[test_mask]

        positions = generate_simple_baseline(premium_test, threshold=0.0)

        engine = ExposureEngine()
        portfolio = engine.build_portfolio_returns(positions, premium_test)

        equity = build_equity_curve(portfolio["net_returns"])
        dd = compute_drawdown(equity)

        return BacktestResult(
            name="Simple Baseline (sign of premium)",
            returns=portfolio["net_returns"],
            positions=portfolio["scaled_positions"],
            equity=equity,
            drawdown=dd,
            trades=[],
            diagnostics=pd.DataFrame(),
            risk_overrides=[],
            forecast_quality=None,
            regime_series=None,
        )

    def run_buy_and_hold_dispersion(
        self,
        implied_corr: pd.Series,
        avg_corr_realized: pd.Series,
    ) -> BacktestResult:
        """
        Benchmark : long dispersion en permanence (position = +1 constant).
        Capture le premium structurel de corrélation.
        """
        logger.info("=== Running buy-and-hold dispersion ===")

        common = implied_corr.dropna().index.intersection(avg_corr_realized.dropna().index)
        premium = implied_corr.loc[common] - avg_corr_realized.loc[common]

        test_mask = premium.index >= self.test_start
        premium_test = premium[test_mask]

        positions = pd.Series(1.0, index=premium_test.index)

        engine = ExposureEngine()
        portfolio = engine.build_portfolio_returns(positions, premium_test)

        equity = build_equity_curve(portfolio["net_returns"])
        dd = compute_drawdown(equity)

        return BacktestResult(
            name="Buy & Hold Long Dispersion",
            returns=portfolio["net_returns"],
            positions=portfolio["scaled_positions"],
            equity=equity,
            drawdown=dd,
            trades=[],
            diagnostics=pd.DataFrame(),
            risk_overrides=[],
            forecast_quality=None,
            regime_series=None,
        )

    def run_all_strategies(
        self,
        implied_corr: pd.Series,
        avg_corr_realized: pd.Series,
        vix: pd.Series,
        index_rv: Optional[pd.Series] = None,
    ) -> Dict[str, BacktestResult]:
        """
        Exécute tous les backtests et retourne les résultats.
        """
        results = {}

        results["main"] = self.run_main_strategy(
            implied_corr, avg_corr_realized, vix, index_rv
        )

        if BACKTEST_CONFIG.run_no_regime_filter:
            results["no_regime"] = self.run_no_regime_strategy(
                implied_corr, avg_corr_realized, vix
            )

        if BACKTEST_CONFIG.run_simple_baseline:
            results["simple"] = self.run_simple_baseline(
                implied_corr, avg_corr_realized
            )

        if BACKTEST_CONFIG.run_buy_and_hold:
            results["buy_hold"] = self.run_buy_and_hold_dispersion(
                implied_corr, avg_corr_realized
            )

        return results

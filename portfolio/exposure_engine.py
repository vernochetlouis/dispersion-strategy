"""
Portfolio / Exposure Engine.

=== Rôle ===
Convertit les signaux de position (-1 à +1 continu) en allocations concrètes
avec sizing par risque, contraintes d'exposition, et coûts de transaction.

=== Proxy vs Réalité ===

En VRAI desk dispersion :
- Position = combinaison de variance swaps index + basket
- Sizing en notionnel vega (ex: short 100k vega SPX, long 100k vega panier)
- Delta hedging continu
- Gamma/vanna/vomma monitoring

En VERSION PROXY (ce qu'on fait) :
- Position = signal × sizing_factor
- Sizing calibré pour target vol du portefeuille
- Pas de greeks réels
- P&L simulé via le premium de corrélation
- Les coûts de transaction sont appliqués comme un spread forfaitaire

=== Sizing method ===

Vol-target sizing :
    notional = (vol_target / estimated_strategy_vol) × capital
    position_size = signal × notional × regime_scaling

Le estimated_strategy_vol est calculé rolling sur les returns passés de la stratégie.
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional, Tuple
import logging

from config.settings import PORTFOLIO_CONFIG, RISK_CONFIG

logger = logging.getLogger(__name__)


class ExposureEngine:
    """
    Gère le sizing et les contraintes d'exposition du portefeuille.
    """

    def __init__(
        self,
        initial_capital: float = PORTFOLIO_CONFIG.initial_capital,
        vol_target: float = PORTFOLIO_CONFIG.vol_target,
        max_gross_exposure: float = PORTFOLIO_CONFIG.max_gross_exposure,
        rebalance_freq: int = PORTFOLIO_CONFIG.rebalance_frequency,
        tc_bps: float = PORTFOLIO_CONFIG.transaction_cost_bps,
        slippage_bps: float = PORTFOLIO_CONFIG.slippage_bps,
    ):
        self.initial_capital = initial_capital
        self.vol_target = vol_target
        self.max_gross_exposure = max_gross_exposure
        self.rebalance_freq = rebalance_freq
        self.tc_bps = tc_bps
        self.slippage_bps = slippage_bps

    def compute_strategy_returns(
        self,
        positions: pd.Series,
        premium: pd.Series,
        forecast_horizon: int = 21,
    ) -> pd.Series:
        """
        Calcule les rendements quotidiens de la stratégie.

        Le rendement de la stratégie de dispersion est approximé comme :

            r_strat_t = position_t × Δ(premium)_t

        où Δ(premium)_t = premium_t - premium_{t-1}

        Quand on est LONG DISPERSION (position > 0, short corr) :
        - On profite quand le premium diminue (corr implicite converge vers réalisée)
        - On perd quand le premium augmente (corr implicite diverge)

        Note : c'est un proxy de P&L. Le vrai P&L serait :
        - variance swap P&L = (K² - RV²) × notional / 2K
        - avec K = strike variance (≈ implied var) et RV = realized var
        """
        common = positions.dropna().index.intersection(premium.dropna().index)
        pos = positions.loc[common]
        prem = premium.loc[common]

        # Variation quotidienne du premium
        dpremium = -prem.diff()  # signe négatif : long disp profite quand premium baisse

        # Returns bruts
        raw_returns = pos.shift(1) * dpremium  # position d'hier × mouvement d'aujourd'hui

        raw_returns.name = "strategy_returns"
        return raw_returns.dropna()

    def apply_vol_target_sizing(
        self,
        raw_returns: pd.Series,
        positions: pd.Series,
        lookback: int = 63,
    ) -> Tuple[pd.Series, pd.Series]:
        """
        Applique le vol-target sizing.

        scaled_position = position × (vol_target / realized_strategy_vol)
        clippé par max_gross_exposure.

        Returns
        -------
        scaled_positions : pd.Series
        leverage : pd.Series — le levier appliqué
        """
        # Realized vol de la stratégie (rolling)
        strat_vol = raw_returns.rolling(
            window=lookback, min_periods=lookback // 2
        ).std() * np.sqrt(252)

        # Levier
        leverage = self.vol_target / strat_vol.replace(0, np.nan)
        leverage = leverage.clip(0.1, self.max_gross_exposure)

        # Appliquer
        common = positions.index.intersection(leverage.dropna().index)
        scaled_positions = positions.loc[common] * leverage.loc[common]
        scaled_positions = scaled_positions.clip(-self.max_gross_exposure, self.max_gross_exposure)

        return scaled_positions, leverage

    def apply_transaction_costs(
        self,
        returns: pd.Series,
        positions: pd.Series,
    ) -> Tuple[pd.Series, pd.Series]:
        """
        Applique les coûts de transaction et le slippage.

        Coût = |Δposition| × (tc_bps + slippage_bps) / 10000

        Returns
        -------
        net_returns : pd.Series — returns après coûts
        costs : pd.Series — coûts de transaction
        """
        total_cost_rate = (self.tc_bps + self.slippage_bps) / 10_000
        position_changes = positions.diff().abs()
        costs = position_changes * total_cost_rate

        common = returns.index.intersection(costs.dropna().index)
        net_returns = returns.loc[common] - costs.loc[common]

        return net_returns, costs.loc[common]

    def apply_rebalance_filter(
        self,
        positions: pd.Series,
    ) -> pd.Series:
        """
        Applique la fréquence de rebalancement.

        On ne rebalance que tous les N jours.
        Entre deux rebalancings, la position est maintenue constante.
        """
        rebalanced = positions.copy()
        last_rebalance = 0

        for i in range(1, len(positions)):
            if (i - last_rebalance) < self.rebalance_freq:
                rebalanced.iloc[i] = rebalanced.iloc[i - 1]
            else:
                last_rebalance = i

        return rebalanced

    def build_portfolio_returns(
        self,
        positions: pd.Series,
        premium: pd.Series,
        regime_names: Optional[pd.Series] = None,
    ) -> Dict[str, pd.Series]:
        """
        Pipeline complet : positions → returns net de coûts.

        Returns
        -------
        dict avec :
            "raw_returns"      : returns bruts
            "scaled_positions" : positions après vol-target
            "net_returns"      : returns après coûts
            "costs"            : coûts de transaction
            "leverage"         : levier appliqué
            "turnover"         : turnover quotidien
        """
        # 1. Filtrer par fréquence de rebalancement
        rebalanced_positions = self.apply_rebalance_filter(positions)

        # 2. Calculer les returns bruts
        raw_returns = self.compute_strategy_returns(rebalanced_positions, premium)

        # 3. Vol-target sizing
        scaled_positions, leverage = self.apply_vol_target_sizing(
            raw_returns, rebalanced_positions
        )

        # 4. Recalculer les returns avec les positions scalées
        scaled_returns = self.compute_strategy_returns(scaled_positions, premium)

        # 5. Appliquer les coûts de transaction
        net_returns, costs = self.apply_transaction_costs(scaled_returns, scaled_positions)

        # 6. Turnover
        turnover = scaled_positions.diff().abs()

        return {
            "raw_returns": raw_returns,
            "scaled_positions": scaled_positions,
            "net_returns": net_returns,
            "costs": costs,
            "leverage": leverage,
            "turnover": turnover,
        }


def build_equity_curve(returns: pd.Series, initial_capital: float = 1.0) -> pd.Series:
    """Construit la courbe d'equity à partir des returns."""
    equity = (1 + returns).cumprod() * initial_capital
    equity.name = "equity"
    return equity


def compute_drawdown(equity: pd.Series) -> pd.Series:
    """Calcule le drawdown en % par rapport au high-water mark."""
    hwm = equity.expanding().max()
    drawdown = (equity - hwm) / hwm
    drawdown.name = "drawdown"
    return drawdown

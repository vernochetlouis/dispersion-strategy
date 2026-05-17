"""
Signal principal de la stratégie : Conditional Dispersion / Correlation Risk Premium.

=== Logique du signal ===

Signal = z-score(ρ_implied - E[ρ_realized_future])

- Quand signal > seuil_long  → LONG DISPERSION (short corrélation)
  Interprétation : le marché surestime la corrélation future → on vend cette surestimation
  En desk options : short index variance, long basket variance (composants)

- Quand signal < seuil_short → SHORT DISPERSION (long corrélation)
  Interprétation : le marché sous-estime la corrélation future → on achète
  En desk options : long index variance, short basket variance

- Quand |signal| < dead_zone → NO TRADE
  Le premium est trop faible pour compenser les coûts et le risque de modèle

=== Conditionnement par régime ===

Le signal brut est modulé par le filtre de régime :
- CALM     : signal activé, sizing plein
- ELEVATED : signal activé, sizing réduit (0.7×)
- STRESS   : signal activé seulement si very strong, sizing minimal (0.3×)
- CRISIS   : signal DÉSACTIVÉ, position à zéro

=== Proxy P&L ===

En l'absence de vraies options, le P&L du trade est approximé comme :

    P&L_t ∝ signal_t × (ρ_implied_t - ρ_realized_{t,t+h})

C'est un backtest de SIGNAL, pas d'exécution. Le P&L réel dépendrait de :
- l'exécution des variance swaps ou straddles
- les greeks et le rebalancement delta
- le bid-ask des options
- la gestion du gamma et du vega

=== Entrée / sortie ===

ENTRÉE :
1. signal > entry_threshold (ou < -entry_threshold)
2. confirmation : le signal reste au-dessus pendant N jours
3. le régime autorise le trade
4. pas de stop-loss actif

SORTIE :
1. convergence : |signal| < exit_threshold
2. time stop : holding_period > max_holding_period
3. stop-loss : perte > trade_stop_loss
4. regime exit : passage en regime "crisis"
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional, Tuple
from enum import Enum
from dataclasses import dataclass
import logging

from config.settings import SIGNAL_CONFIG, PORTFOLIO_CONFIG

logger = logging.getLogger(__name__)


class Position(Enum):
    LONG_DISPERSION = 1    # short correlation
    NO_POSITION = 0
    SHORT_DISPERSION = -1  # long correlation


@dataclass
class TradeRecord:
    """Enregistrement d'un trade."""
    entry_date: pd.Timestamp
    exit_date: Optional[pd.Timestamp]
    direction: Position
    entry_signal: float
    exit_signal: Optional[float]
    entry_premium: float
    exit_reason: str
    pnl: float
    holding_days: int
    regime_at_entry: str


class DispersionSignal:
    """
    Génère le signal de dispersion et les positions de trading.
    """

    def __init__(
        self,
        entry_long: float = SIGNAL_CONFIG.entry_long_dispersion,
        entry_short: float = SIGNAL_CONFIG.entry_short_dispersion,
        exit_threshold: float = SIGNAL_CONFIG.exit_threshold,
        dead_zone: float = SIGNAL_CONFIG.dead_zone_pct,
        max_holding: int = SIGNAL_CONFIG.max_holding_period,
        confirmation_days: int = SIGNAL_CONFIG.confirmation_days,
    ):
        self.entry_long = entry_long
        self.entry_short = entry_short
        self.exit_threshold = exit_threshold
        self.dead_zone = dead_zone
        self.max_holding = max_holding
        self.confirmation_days = confirmation_days

    def compute_raw_signal(
        self,
        implied_corr: pd.Series,
        forecast_corr: pd.Series,
        zscore_window: int = SIGNAL_CONFIG.zscore_window,
    ) -> Tuple[pd.Series, pd.Series]:
        """
        Calcule le signal brut et son z-score.

        Returns
        -------
        premium : pd.Series — corrélation risk premium brut
        zscore  : pd.Series — z-score normalisé du premium
        """
        common = implied_corr.dropna().index.intersection(forecast_corr.dropna().index)
        impl = implied_corr.loc[common]
        fcast = forecast_corr.loc[common]

        premium = impl - fcast
        premium.name = "correlation_premium"

        mu = premium.rolling(window=zscore_window, min_periods=zscore_window // 2).mean()
        sigma = premium.rolling(window=zscore_window, min_periods=zscore_window // 2).std()
        zscore = (premium - mu) / sigma.replace(0, np.nan)
        zscore.name = "signal_zscore"

        return premium, zscore

    def generate_positions(
        self,
        zscore: pd.Series,
        premium: pd.Series,
        regime_names: pd.Series,
        regime_scaling: Optional[Dict[str, float]] = None,
    ) -> Tuple[pd.Series, pd.DataFrame, list]:
        """
        Génère les positions de trading avec toutes les règles.

        Returns
        -------
        positions    : pd.Series — position target (-1, 0, +1) × regime_scaling
        diagnostics  : pd.DataFrame — détails du signal, régime, position
        trades       : list[TradeRecord] — journal des trades
        """
        if regime_scaling is None:
            regime_scaling = PORTFOLIO_CONFIG.regime_scaling

        # Aligner toutes les séries
        common = (
            zscore.dropna().index
            .intersection(premium.dropna().index)
            .intersection(regime_names.index)
        )
        zscore = zscore.loc[common]
        premium = premium.loc[common]
        regime_names = regime_names.loc[common]

        positions = pd.Series(0.0, index=common)
        current_position = Position.NO_POSITION
        entry_date = None
        entry_signal = 0.0
        entry_premium = 0.0
        entry_regime = "unknown"
        confirmation_count = 0
        holding_days = 0

        trades = []

        for i, date in enumerate(common):
            sig = zscore.iloc[i]
            prem = premium.iloc[i]
            regime = regime_names.iloc[i]
            scaling = regime_scaling.get(regime, 0.0)

            if np.isnan(sig):
                positions.iloc[i] = 0.0
                continue

            # === LOGIQUE DE SORTIE ===
            if current_position != Position.NO_POSITION:
                holding_days += 1
                exit_reason = None

                # 1. Regime crisis → exit immédiat
                if regime == "crisis":
                    exit_reason = "regime_crisis"

                # 2. Time stop
                elif holding_days >= self.max_holding:
                    exit_reason = "time_stop"

                # 3. Convergence du signal
                elif current_position == Position.LONG_DISPERSION and sig < self.exit_threshold:
                    exit_reason = "convergence"
                elif current_position == Position.SHORT_DISPERSION and sig > -self.exit_threshold:
                    exit_reason = "convergence"

                # 4. Signal s'inverse fortement
                elif current_position == Position.LONG_DISPERSION and sig < self.entry_short:
                    exit_reason = "signal_reversal"
                elif current_position == Position.SHORT_DISPERSION and sig > self.entry_long:
                    exit_reason = "signal_reversal"

                if exit_reason:
                    # Calculer le P&L du trade
                    realized_pnl = self._compute_trade_pnl(
                        current_position, entry_premium, prem, holding_days
                    )

                    trades.append(TradeRecord(
                        entry_date=entry_date,
                        exit_date=date,
                        direction=current_position,
                        entry_signal=entry_signal,
                        exit_signal=sig,
                        entry_premium=entry_premium,
                        exit_reason=exit_reason,
                        pnl=realized_pnl,
                        holding_days=holding_days,
                        regime_at_entry=entry_regime,
                    ))

                    current_position = Position.NO_POSITION
                    holding_days = 0
                    confirmation_count = 0
                    positions.iloc[i] = 0.0
                    continue

                # Position maintenue
                positions.iloc[i] = current_position.value * scaling
                continue

            # === LOGIQUE D'ENTRÉE ===
            # Pas de trade en crisis
            if scaling == 0.0:
                positions.iloc[i] = 0.0
                confirmation_count = 0
                continue

            # Dead zone check
            if abs(prem) < self.dead_zone:
                positions.iloc[i] = 0.0
                confirmation_count = 0
                continue

            # Check signal threshold avec confirmation
            if sig > self.entry_long:
                confirmation_count = confirmation_count + 1 if confirmation_count > 0 else 1
                if confirmation_count >= self.confirmation_days:
                    current_position = Position.LONG_DISPERSION
                    entry_date = date
                    entry_signal = sig
                    entry_premium = prem
                    entry_regime = regime
                    holding_days = 0
                    positions.iloc[i] = current_position.value * scaling
                    confirmation_count = 0
                    continue

            elif sig < self.entry_short:
                confirmation_count = confirmation_count - 1 if confirmation_count < 0 else -1
                if confirmation_count <= -self.confirmation_days:
                    current_position = Position.SHORT_DISPERSION
                    entry_date = date
                    entry_signal = sig
                    entry_premium = prem
                    entry_regime = regime
                    holding_days = 0
                    positions.iloc[i] = current_position.value * scaling
                    confirmation_count = 0
                    continue
            else:
                confirmation_count = 0

            positions.iloc[i] = 0.0

        # Close any open trade at end
        if current_position != Position.NO_POSITION:
            trades.append(TradeRecord(
                entry_date=entry_date,
                exit_date=common[-1],
                direction=current_position,
                entry_signal=entry_signal,
                exit_signal=float(zscore.iloc[-1]),
                entry_premium=entry_premium,
                exit_reason="end_of_data",
                pnl=self._compute_trade_pnl(
                    current_position, entry_premium, float(premium.iloc[-1]), holding_days
                ),
                holding_days=holding_days,
                regime_at_entry=entry_regime,
            ))

        # Diagnostics
        diagnostics = pd.DataFrame({
            "signal_zscore": zscore,
            "premium_raw": premium,
            "regime": regime_names,
            "position": positions,
        })

        logger.info(
            "Generated %d trades — %d long disp, %d short disp",
            len(trades),
            sum(1 for t in trades if t.direction == Position.LONG_DISPERSION),
            sum(1 for t in trades if t.direction == Position.SHORT_DISPERSION),
        )

        return positions, diagnostics, trades

    def _compute_trade_pnl(
        self,
        direction: Position,
        entry_premium: float,
        exit_premium: float,
        holding_days: int,
    ) -> float:
        """
        Proxy P&L d'un trade de dispersion.

        Long dispersion (short corr) : on profite quand le premium BAISSE
        (ie quand la corr implicite converge vers la réalisée)

        P&L ∝ direction × (entry_premium - exit_premium)

        C'est une simplification majeure. Le vrai P&L dépend de :
        - le path de la variance réalisée
        - le gamma P&L day by day
        - le coût du delta hedging
        - le bid-ask à l'entrée et la sortie
        """
        if direction == Position.LONG_DISPERSION:
            # On est short corrélation → on profite quand le premium baisse
            return entry_premium - exit_premium
        elif direction == Position.SHORT_DISPERSION:
            # On est long corrélation → on profite quand le premium monte
            return exit_premium - entry_premium
        return 0.0


def generate_no_regime_positions(
    zscore: pd.Series,
    premium: pd.Series,
    entry_long: float = SIGNAL_CONFIG.entry_long_dispersion,
    entry_short: float = SIGNAL_CONFIG.entry_short_dispersion,
    exit_threshold: float = SIGNAL_CONFIG.exit_threshold,
) -> pd.Series:
    """
    Baseline sans filtre de régime — pour comparaison.
    Même logique mais avec scaling = 1.0 tout le temps.
    """
    fake_regimes = pd.Series("calm", index=zscore.index)
    signal_gen = DispersionSignal(
        entry_long=entry_long,
        entry_short=entry_short,
        exit_threshold=exit_threshold,
    )
    positions, _, _ = signal_gen.generate_positions(
        zscore, premium, fake_regimes,
        regime_scaling={"calm": 1.0, "elevated": 1.0, "stress": 1.0, "crisis": 1.0},
    )
    return positions


def generate_simple_baseline(
    premium: pd.Series,
    threshold: float = 0.0,
) -> pd.Series:
    """
    Baseline encore plus simple : position = sign(premium).
    Long dispersion quand premium > 0, short quand < 0.
    """
    positions = pd.Series(0.0, index=premium.index)
    positions[premium > threshold] = 1.0
    positions[premium < -threshold] = -1.0
    return positions

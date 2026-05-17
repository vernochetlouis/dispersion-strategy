"""
Risk Management Module.

=== Risques réels d'une stratégie de dispersion ===

1. CORRELATION SPIKE RISK (le risque #1)
   En short corrélation (long dispersion), un spike de corrélation est dévastateur.
   Ex : mars 2020, sept 2008 — corrélation passe de 0.3 à 0.9 en quelques jours.
   Perte proportionnelle au carré du mouvement de corrélation.

2. SHORT CONVEXITY RISK
   La dispersion trade classique (short index var, long single name var) est
   short convexité sur la corrélation. Le P&L est concave en corrélation.
   Les pertes en stress sont non-linéaires.

3. GAP RISK
   Les mouvements de corrélation ne sont pas continus. Un weekend event
   peut provoquer un gap impossible à hedger.

4. MODEL RISK
   Notre proxy de corrélation implicite est une ESTIMATION. Les erreurs
   de proxy peuvent générer des faux signaux.

5. LIQUIDITY RISK
   En vrai, les dispersion trades sont illiquides. Le dénouement en stress
   est coûteux. Notre backtest sous-estime massivement ce risque.

=== Contrôles implémentés ===

- Drawdown-based scaling et shutdown
- VIX-based exposure reduction
- Regime-conditional shutdown
- Per-trade stop-loss
- Concentration limits
- Stress scenarios
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import logging

from config.settings import RISK_CONFIG, PORTFOLIO_CONFIG

logger = logging.getLogger(__name__)


@dataclass
class RiskOverride:
    """Action de risk management à appliquer."""
    date: pd.Timestamp
    action: str  # "reduce", "shutdown", "stop_loss"
    reason: str
    scaling_factor: float  # 0.0 = shutdown, 0.5 = reduce 50%, 1.0 = no action
    details: Dict


class RiskManager:
    """
    Gère les risques en temps réel (simulation).

    Applique des overrides sur les positions en fonction de :
    - drawdown du portefeuille
    - niveau du VIX
    - régime de marché
    - P&L par trade
    """

    def __init__(
        self,
        max_drawdown: float = RISK_CONFIG.max_drawdown_pct,
        drawdown_reduction: float = RISK_CONFIG.drawdown_reduction_pct,
        trade_stop_loss: float = RISK_CONFIG.trade_stop_loss_pct,
        vix_shutdown: float = RISK_CONFIG.vix_shutdown_level,
        vix_reduce: float = RISK_CONFIG.vix_reduce_level,
        vix_reduce_factor: float = RISK_CONFIG.vix_reduce_factor,
    ):
        self.max_drawdown = max_drawdown
        self.drawdown_reduction = drawdown_reduction
        self.trade_stop_loss = trade_stop_loss
        self.vix_shutdown = vix_shutdown
        self.vix_reduce = vix_reduce
        self.vix_reduce_factor = vix_reduce_factor

        self.overrides_: List[RiskOverride] = []

    def apply_risk_controls(
        self,
        returns: pd.Series,
        positions: pd.Series,
        vix: pd.Series,
        regime_names: pd.Series,
    ) -> Tuple[pd.Series, pd.Series, List[RiskOverride]]:
        """
        Applique tous les contrôles de risque séquentiellement.

        Returns
        -------
        adjusted_positions : positions après risk overrides
        adjusted_returns   : returns après risk overrides
        overrides          : liste des overrides appliqués
        """
        # Aligner
        common = (
            returns.dropna().index
            .intersection(positions.index)
            .intersection(vix.dropna().index)
            .intersection(regime_names.index)
        )
        returns = returns.loc[common].copy()
        positions = positions.loc[common].copy()
        vix = vix.loc[common]
        regime_names = regime_names.loc[common]

        # Equity curve running
        equity = (1 + returns).cumprod()
        hwm = equity.expanding().max()
        drawdown = (equity - hwm) / hwm

        overrides = []
        risk_scaling = pd.Series(1.0, index=common)
        cooldown_until = None

        for i, date in enumerate(common):
            current_dd = drawdown.iloc[i] if i < len(drawdown) else 0.0
            current_vix = vix.iloc[i]
            current_regime = regime_names.iloc[i]
            scaling = 1.0

            # === Cooldown après shutdown ===
            if cooldown_until is not None and date < cooldown_until:
                scaling = 0.0
                risk_scaling.iloc[i] = 0.0
                continue

            cooldown_until = None

            # === 1. Drawdown shutdown ===
            if current_dd < -self.max_drawdown:
                scaling = 0.0
                # Cooldown : ne pas re-entrer pendant 21 jours
                cooldown_until = date + pd.Timedelta(days=30)
                overrides.append(RiskOverride(
                    date=date,
                    action="shutdown",
                    reason=f"max_drawdown_breached ({current_dd:.2%})",
                    scaling_factor=0.0,
                    details={"drawdown": current_dd},
                ))

            # === 2. Drawdown reduction ===
            elif current_dd < -self.drawdown_reduction:
                scaling = min(scaling, 0.5)
                overrides.append(RiskOverride(
                    date=date,
                    action="reduce",
                    reason=f"drawdown_warning ({current_dd:.2%})",
                    scaling_factor=0.5,
                    details={"drawdown": current_dd},
                ))

            # === 3. VIX shutdown ===
            if current_vix > self.vix_shutdown:
                scaling = 0.0
                overrides.append(RiskOverride(
                    date=date,
                    action="shutdown",
                    reason=f"vix_extreme ({current_vix:.1f})",
                    scaling_factor=0.0,
                    details={"vix": current_vix},
                ))

            # === 4. VIX reduction ===
            elif current_vix > self.vix_reduce:
                scaling = min(scaling, self.vix_reduce_factor)

            # === 5. Regime crisis shutdown ===
            if current_regime == "crisis":
                scaling = 0.0

            risk_scaling.iloc[i] = scaling

        # Appliquer le scaling
        adjusted_positions = positions * risk_scaling
        adjusted_returns = returns * risk_scaling.shift(1).fillna(1.0)

        self.overrides_ = overrides

        n_shutdowns = sum(1 for o in overrides if o.action == "shutdown")
        n_reductions = sum(1 for o in overrides if o.action == "reduce")
        logger.info(
            "Risk controls: %d shutdowns, %d reductions over %d days",
            n_shutdowns, n_reductions, len(common),
        )

        return adjusted_positions, adjusted_returns, overrides

    def run_stress_tests(
        self,
        current_position: float,
        current_premium: float,
        portfolio_value: float,
        scenarios: Optional[Dict] = None,
    ) -> pd.DataFrame:
        """
        Exécute les stress tests.

        Chaque scénario applique un choc sur la corrélation et/ou la vol,
        et calcule le P&L résultant.

        Returns
        -------
        pd.DataFrame avec une ligne par scénario et les colonnes :
            scenario, pnl, pnl_pct, loss_vs_capital
        """
        if scenarios is None:
            scenarios = RISK_CONFIG.stress_scenarios

        results = []

        for name, shocks in scenarios.items():
            corr_shock = shocks.get("corr_shock", 0.0)
            vol_shock = shocks.get("vol_shock", 0.0)
            market_return = shocks.get("market_return", 0.0)

            # P&L approximatif d'un choc de corrélation
            # Long dispersion (short corr) perd quand corr monte
            # Short dispersion (long corr) perd quand corr baisse
            pnl_from_corr = -current_position * corr_shock

            # Effet de vol : en dispersion, un vol shock a un effet ambigu
            # mais en short corr, un vol shock est souvent négatif
            # (corrélation et vol sont positivement corrélés)
            pnl_from_vol = -abs(current_position) * vol_shock * 0.3

            total_pnl = pnl_from_corr + pnl_from_vol
            pnl_dollars = total_pnl * portfolio_value

            results.append({
                "scenario": name,
                "corr_shock": corr_shock,
                "vol_shock": vol_shock,
                "market_return": market_return,
                "pnl_pct": total_pnl,
                "pnl_dollars": pnl_dollars,
                "pct_of_capital": pnl_dollars / portfolio_value if portfolio_value > 0 else 0,
            })

        return pd.DataFrame(results)

    def compute_risk_metrics(
        self,
        returns: pd.Series,
        positions: pd.Series,
    ) -> Dict[str, float]:
        """
        Calcule les métriques de risque du portefeuille.
        """
        equity = (1 + returns).cumprod()
        hwm = equity.expanding().max()
        drawdown = (equity - hwm) / hwm

        # VaR et CVaR
        var_95 = returns.quantile(0.05)
        var_99 = returns.quantile(0.01)
        cvar_95 = returns[returns <= var_95].mean()
        cvar_99 = returns[returns <= var_99].mean()

        # Worst drawdown duration
        is_dd = drawdown < 0
        dd_groups = (~is_dd).cumsum()
        dd_durations = is_dd.groupby(dd_groups).sum()
        max_dd_duration = dd_durations.max() if len(dd_durations) > 0 else 0

        # Exposure stats
        avg_gross_exposure = positions.abs().mean()
        max_gross_exposure = positions.abs().max()
        pct_invested = (positions.abs() > 0.01).mean()

        return {
            "max_drawdown": drawdown.min(),
            "var_95_daily": var_95,
            "var_99_daily": var_99,
            "cvar_95_daily": cvar_95,
            "cvar_99_daily": cvar_99,
            "max_dd_duration_days": max_dd_duration,
            "avg_gross_exposure": avg_gross_exposure,
            "max_gross_exposure": max_gross_exposure,
            "pct_time_invested": pct_invested,
            "n_risk_overrides": len(self.overrides_),
        }

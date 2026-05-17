"""
Central configuration for the Conditional Dispersion / Correlation Risk Premium strategy.

Version retenue : B — Proxy Research / Data Feasible
Raison : pas d'accès aux chaînes d'options complètes. On utilise des proxies
économiquement cohérents (VIX, sector ETFs, realized vol/corr) pour estimer
la corrélation implicite et construire un signal de premium de corrélation.

Ce qui est perdu vs Version A (desk-like) :
- Pas de vrai P&L variance swap / dispersion trade
- Pas de greeks réels (delta, vega, gamma)
- Le backtest est un backtest de signal, pas d'exécution options
- Le sizing est en unités de risque normalisées, pas en notionnel vega

Ce qui est préservé :
- La logique économique du correlation risk premium
- La dynamique implied vs realized correlation
- Le conditionnement par régime
- La structure de portefeuille et de risk management
"""

from dataclasses import dataclass, field
from typing import Dict, List, Tuple
import numpy as np


# ---------------------------------------------------------------------------
# Universe
# ---------------------------------------------------------------------------

INDEX_TICKER = "SPY"
VIX_TICKER = "^VIX"

# GICS sector ETFs — constituants du S&P 500 par secteur
SECTOR_ETFS: Dict[str, str] = {
    "Technology": "XLK",
    "Financials": "XLF",
    "Healthcare": "XLV",
    "Energy": "XLE",
    "Industrials": "XLI",
    "Communication": "XLC",
    "ConsumerDisc": "XLY",
    "ConsumerStaples": "XLP",
    "Materials": "XLB",
    "RealEstate": "XLRE",
    "Utilities": "XLU",
}

# Poids approximatifs des secteurs dans le S&P 500 (mis à jour périodiquement)
# Ces poids sont utilisés pour la décomposition de variance
# En production, on les extrairait dynamiquement des données de l'indice
SECTOR_WEIGHTS: Dict[str, float] = {
    "Technology": 0.30,
    "Financials": 0.13,
    "Healthcare": 0.13,
    "ConsumerDisc": 0.10,
    "Communication": 0.09,
    "Industrials": 0.08,
    "ConsumerStaples": 0.06,
    "Energy": 0.04,
    "Utilities": 0.03,
    "RealEstate": 0.02,
    "Materials": 0.02,
}

ALL_TICKERS: List[str] = [INDEX_TICKER] + list(SECTOR_ETFS.values()) + [VIX_TICKER]

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

DATA_START = "2002-01-01"
DATA_END = "2026-03-31"
DATA_CACHE_DIR = "data/cache"

# ---------------------------------------------------------------------------
# Realized Volatility / Covariance
# ---------------------------------------------------------------------------

# Fenêtres de calcul (jours de trading)
REALIZED_VOL_WINDOWS: List[int] = [21, 63, 126]  # 1M, 3M, 6M
REALIZED_CORR_WINDOWS: List[int] = [21, 63]       # 1M, 3M
ANNUALIZATION_FACTOR = 252

# ---------------------------------------------------------------------------
# Implied Correlation Proxy
# ---------------------------------------------------------------------------

# Le VIX est utilisé comme proxy de la vol implicite de l'indice (annualisée, en %)
# Les vols implicites sectorielles sont estimées via un markup sur la realized vol
# Ce markup capture le fait que IV > RV en moyenne (variance risk premium)
# En production, on utiliserait les IV réelles des options sur ETF sectoriels
IMPLIED_VOL_MARKUP_OVER_REALIZED = 1.15  # IV ≈ 1.15 × RV en moyenne
IMPLIED_VOL_WINDOW = 63  # fenêtre pour estimer la "realized vol de référence"

# ---------------------------------------------------------------------------
# HAR-RV Correlation Forecast
# ---------------------------------------------------------------------------

@dataclass
class HARConfig:
    """Configuration du modèle HAR-RV pour le forecast de corrélation réalisée."""
    # Fenêtres HAR standard (Corsi 2009) : daily, weekly, monthly
    windows: Tuple[int, int, int] = (1, 5, 22)
    # Fenêtre d'estimation rolling
    train_window: int = 504  # 2 ans
    # Horizon de forecast
    forecast_horizon: int = 21  # 1 mois
    # Min observations pour estimer
    min_obs: int = 252


HAR_CONFIG = HARConfig()

# ---------------------------------------------------------------------------
# DCC-GARCH (alternative forecast)
# ---------------------------------------------------------------------------

@dataclass
class DCCConfig:
    """Configuration DCC-GARCH comme forecast alternatif."""
    p: int = 1
    q: int = 1
    train_window: int = 504
    forecast_horizon: int = 21


DCC_CONFIG = DCCConfig()

# ---------------------------------------------------------------------------
# Regime Filter (HMM)
# ---------------------------------------------------------------------------

@dataclass
class RegimeConfig:
    """Configuration du filtre de régime HMM."""
    n_regimes: int = 4  # calm, elevated, stress, crisis
    # Features utilisées pour le HMM
    # VIX level, VIX change, realized vol SPY, realized corr average
    covariance_type: str = "full"
    n_iter: int = 200
    random_state: int = 42
    # Fenêtre de warmup avant de commencer à utiliser le régime
    warmup_period: int = 252
    # Mapping des régimes (ordonné par vol croissante après fitting)
    regime_names: Dict[int, str] = field(default_factory=lambda: {
        0: "calm",
        1: "elevated",
        2: "stress",
        3: "crisis",
    })


REGIME_CONFIG = RegimeConfig()

# ---------------------------------------------------------------------------
# Signal
# ---------------------------------------------------------------------------

@dataclass
class SignalConfig:
    """Configuration du signal de corrélation premium."""
    # Le signal principal : correlation_premium = implied_corr - forecast_realized_corr
    # On normalise par un z-score rolling pour comparabilité temporelle

    # Fenêtre de z-score
    zscore_window: int = 252

    # Seuils d'entrée (en z-score du premium)
    entry_long_dispersion: float = 0.75   # premium élevé → short correlation
    entry_short_dispersion: float = -0.75  # premium faible → long correlation

    # Seuil de sortie (convergence)
    exit_threshold: float = 0.25

    # Filtre : on ne trade pas si le premium brut est dans une zone morte
    dead_zone_pct: float = 0.02  # ±2% de corrélation

    # Time stop (jours de trading)
    max_holding_period: int = 42  # ~2 mois

    # Confirmation : le signal doit persister N jours avant d'entrer
    confirmation_days: int = 3


SIGNAL_CONFIG = SignalConfig()

# ---------------------------------------------------------------------------
# Portfolio / Exposure
# ---------------------------------------------------------------------------

@dataclass
class PortfolioConfig:
    """Configuration de la couche portefeuille."""
    # Capital initial (unités normalisées)
    initial_capital: float = 10_000_000.0

    # Sizing method: "vol_target" ou "fixed_fraction"
    sizing_method: str = "vol_target"

    # Target de volatilité annualisée du portefeuille
    vol_target: float = 0.10  # 10%

    # Limites d'exposition
    max_gross_exposure: float = 1.5  # 150% du capital
    max_single_sector_weight: float = 0.20  # 20% par secteur
    max_concentration: float = 0.30  # top position ≤ 30%

    # Scaling par régime (multiplicateur sur le sizing de base)
    regime_scaling: Dict[str, float] = field(default_factory=lambda: {
        "calm": 1.0,
        "elevated": 0.7,
        "stress": 0.3,
        "crisis": 0.0,  # shutdown total
    })

    # Rebalancing
    rebalance_frequency: int = 5  # jours de trading (hebdomadaire)

    # Transaction costs (one-way, en bps)
    # Pour un vrai dispersion trade options, les coûts seraient beaucoup plus élevés
    # Ici on modélise les coûts de trading ETF comme proxy
    transaction_cost_bps: float = 5.0  # 5 bps one-way

    # Slippage additionnel (bps)
    slippage_bps: float = 3.0


PORTFOLIO_CONFIG = PortfolioConfig()

# ---------------------------------------------------------------------------
# Risk Management
# ---------------------------------------------------------------------------

@dataclass
class RiskConfig:
    """Configuration du risk management."""
    # Stop-loss sur le drawdown du portefeuille
    max_drawdown_pct: float = 0.15  # -15% → shutdown
    drawdown_reduction_pct: float = 0.08  # -8% → réduction 50%

    # Stop-loss par trade (en % du capital alloué au trade)
    trade_stop_loss_pct: float = 0.05  # -5%

    # Regime shutdown : en régime "crisis", exposure → 0
    regime_shutdown: str = "crisis"
    regime_reduce: List[str] = field(default_factory=lambda: ["stress"])

    # Limite de VIX : au-dessus de ce seuil, on coupe
    vix_shutdown_level: float = 45.0
    vix_reduce_level: float = 30.0
    vix_reduce_factor: float = 0.5

    # Concentration limits
    max_sector_loss_pct: float = 0.03  # -3% de loss sur un secteur → cut

    # Stress test scenarios
    stress_scenarios: Dict[str, Dict[str, float]] = field(default_factory=lambda: {
        "correlation_spike": {"corr_shock": 0.30, "vol_shock": 0.15},
        "market_crash": {"market_return": -0.10, "vol_shock": 0.30, "corr_shock": 0.40},
        "vol_explosion": {"vol_shock": 0.50, "corr_shock": 0.20},
        "slow_bleed": {"market_return": -0.03, "vol_shock": 0.05, "corr_shock": 0.10},
    })


RISK_CONFIG = RiskConfig()

# ---------------------------------------------------------------------------
# Backtest
# ---------------------------------------------------------------------------

@dataclass
class BacktestConfig:
    """Configuration du backtest."""
    # Walk-forward
    train_window: int = 504    # 2 ans
    validation_window: int = 126  # 6 mois
    test_start: str = "2008-01-01"  # début du test out-of-sample

    # Fréquence de recalibration du modèle
    recalibration_frequency: int = 63  # trimestriel

    # Comparaisons obligatoires
    run_no_regime_filter: bool = True
    run_simple_baseline: bool = True
    run_buy_and_hold: bool = True

    # Seed
    random_state: int = 42


BACKTEST_CONFIG = BacktestConfig()

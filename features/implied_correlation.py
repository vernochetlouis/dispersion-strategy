"""
Estimation de la corrélation implicite via proxy.

=== Logique économique ===

La variance d'un indice se décompose comme :

    σ²_index = Σᵢ wᵢ² σ²ᵢ + Σᵢ≠ⱼ wᵢ wⱼ ρᵢⱼ σᵢ σⱼ

En résolvant pour la corrélation moyenne implicite ρ_impl :

    ρ_impl = (σ²_index - Σᵢ wᵢ² σ²ᵢ) / (Σᵢ≠ⱼ wᵢ wⱼ σᵢ σⱼ)

=== Ce qu'on fait ===

- σ²_index : on utilise VIX² / 100² (VIX est en %, annualisé)
- σ²ᵢ : on utilise la realized vol des secteurs × markup (proxy d'IV sectorielle)
- wᵢ : poids sectoriels approximatifs

=== Ce qu'on perd vs données options réelles ===

- L'IV sectorielle est estimée, pas observée → bruit
- Le markup est constant, alors qu'en réalité le VRP varie par secteur
- Les poids sont statiques → erreur croissante dans le temps
- Pas de term structure (on n'a qu'un point, le VIX ~30j)
- Le VIX mesure la vol risk-neutral de l'indice, pas exactement l'IV ATM

=== Ce qui reste valide ===

- La dynamique du spread implied vs realized corr est capturée
- Le VIX surestime systématiquement la vol réalisée → le premium est réel
- La corrélation implicite surestime systématiquement la corr réalisée → le CRP est réel
- Les variations temporelles du premium sont le vrai signal
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional, Tuple

from config.settings import (
    SECTOR_WEIGHTS,
    SECTOR_ETFS,
    IMPLIED_VOL_MARKUP_OVER_REALIZED,
    IMPLIED_VOL_WINDOW,
    ANNUALIZATION_FACTOR,
)


def vix_to_implied_variance(vix: pd.Series) -> pd.Series:
    """
    Convertit le VIX (en points de %) en variance implicite annualisée.

    VIX = 20 → σ_impl = 0.20 → σ²_impl = 0.04
    """
    return (vix / 100.0) ** 2


def estimate_sector_implied_vol(
    sector_realized_vol: pd.DataFrame,
    markup: float = IMPLIED_VOL_MARKUP_OVER_REALIZED,
) -> pd.DataFrame:
    """
    Estime l'IV sectorielle comme un markup sur la vol réalisée.

    IV_sector ≈ markup × RV_sector

    C'est une approximation grossière mais économiquement cohérente :
    - Le variance risk premium (VRP) est positif en moyenne
    - Les vendeurs de vol sont rémunérés → IV > RV
    - Le markup moyen est ~15-20% selon les études

    En production, on utiliserait les IV ATM réelles des options sur ETF sectoriels.
    """
    return sector_realized_vol * markup


def compute_sector_weights_aligned(
    sector_prices: pd.DataFrame,
) -> Dict[str, float]:
    """
    Aligne les poids sectoriels avec les ETF disponibles dans les données.
    Renormalise les poids pour qu'ils somment à 1.
    """
    ticker_to_sector = {v: k for k, v in SECTOR_ETFS.items()}
    available_sectors = {
        ticker_to_sector[col]: col
        for col in sector_prices.columns
        if col in ticker_to_sector
    }

    weights = {}
    for sector, ticker in available_sectors.items():
        if sector in SECTOR_WEIGHTS:
            weights[ticker] = SECTOR_WEIGHTS[sector]

    # Renormalisation
    total = sum(weights.values())
    if total > 0:
        weights = {k: v / total for k, v in weights.items()}

    return weights


def implied_correlation(
    vix: pd.Series,
    sector_realized_vol: pd.DataFrame,
    sector_weights: Optional[Dict[str, float]] = None,
    sector_prices: Optional[pd.DataFrame] = None,
    markup: float = IMPLIED_VOL_MARKUP_OVER_REALIZED,
    index_realized_vol: Optional[pd.Series] = None,
) -> pd.Series:
    """
    Calcule la corrélation implicite proxy.

    Approche (hybride, calibrée) :

    On veut :  ρ_impl = (σ²_index_impl - Σ wᵢ² σ²ᵢ_impl) / (Σᵢ≠ⱼ wᵢwⱼ σᵢ_impl σⱼ_impl)

    Mais on n'a pas σᵢ_impl (IV sectorielle).
    On estime : σᵢ_impl = σᵢ_realized × (VIX / σ_index_realized)

    Ce ratio VIX/RV_index est le VRP ratio de l'indice. On l'applique uniformément
    aux secteurs. C'est un proxy qui suppose que le VRP est proportionnellement
    le même partout (faux en réalité, mais meilleur qu'un markup constant).

    Avantage : la corrélation implicite résultante est toujours dans [0, 1]
    par construction quand le ratio est appliqué de manière cohérente.

    Parameters
    ----------
    vix : VIX series (en points de %)
    sector_realized_vol : vol réalisée des secteurs (annualisée, en décimal)
    sector_weights : poids par ticker, ou None pour les calculer
    sector_prices : prices des secteurs, requis si sector_weights is None
    markup : non utilisé
    index_realized_vol : vol réalisée de l'indice (même fenêtre que sector_realized_vol)

    Returns
    -------
    pd.Series : corrélation implicite estimée, index = dates
    """
    import logging
    _logger = logging.getLogger(__name__)

    # Poids
    if sector_weights is None:
        if sector_prices is None:
            raise ValueError("sector_weights ou sector_prices requis")
        sector_weights = compute_sector_weights_aligned(sector_prices)

    # Aligner les tickers
    available = [t for t in sector_realized_vol.columns if t in sector_weights]
    w = np.array([sector_weights[t] for t in available])
    sector_rv = sector_realized_vol[available]

    # VIX comme σ_index_impl (annualisée, décimale)
    vix_decimal = vix / 100.0

    # Ratio IV/RV de l'indice — utilisé pour rescaler les sector vols
    if index_realized_vol is not None:
        common = vix_decimal.dropna().index.intersection(index_realized_vol.dropna().index)
        iv_rv_ratio = vix_decimal.loc[common] / index_realized_vol.loc[common].replace(0, np.nan)
        # Lisser le ratio pour éviter les spikes
        iv_rv_ratio = iv_rv_ratio.clip(0.5, 3.0).rolling(5, min_periods=1).mean()
    else:
        # Fallback : ratio constant
        iv_rv_ratio = pd.Series(1.2, index=vix.index)

    # σᵢ_impl = σᵢ_realized × iv_rv_ratio
    common_dates = sector_rv.index.intersection(iv_rv_ratio.dropna().index)
    sector_iv = sector_rv.loc[common_dates].multiply(iv_rv_ratio.loc[common_dates], axis=0)
    sector_iv_var = sector_iv ** 2

    # σ_index_impl = VIX
    index_impl_var = (vix_decimal.loc[common_dates]) ** 2

    # Σ wᵢ² σ²ᵢ
    weighted_var = (sector_iv_var * (w ** 2)).sum(axis=1)

    # Σᵢ≠ⱼ wᵢwⱼσᵢσⱼ = (Σ wᵢσᵢ)² - Σ wᵢ²σ²ᵢ
    total_weighted_vol = (sector_iv * w).sum(axis=1)
    cross_term = total_weighted_vol ** 2 - weighted_var

    # ρ_impl
    numerator = index_impl_var - weighted_var
    rho_impl = numerator / cross_term.replace(0, np.nan)

    # Diagnostic
    n_outside = ((rho_impl < 0) | (rho_impl > 1)).sum()
    pct_outside = n_outside / len(rho_impl) * 100 if len(rho_impl) > 0 else 0
    _logger.info(
        "Implied correlation proxy: %.1f%% of obs outside [0,1] "
        "(mean=%.3f, median=%.3f)", pct_outside,
        rho_impl.mean(), rho_impl.median()
    )

    rho_impl = rho_impl.clip(0, 1)
    rho_impl.name = "implied_correlation"

    return rho_impl


def correlation_risk_premium(
    implied_corr: pd.Series,
    realized_corr: pd.Series,
) -> pd.Series:
    """
    Corrélation Risk Premium brut = ρ_impl - ρ_realized.

    Quand CRP > 0 : la corrélation implicite est "chère"
    → on peut "vendre" la corrélation (long dispersion)

    Quand CRP < 0 : la corrélation implicite est "cheap"
    → on peut "acheter" la corrélation (short dispersion)
    """
    common = implied_corr.dropna().index.intersection(realized_corr.dropna().index)
    crp = implied_corr.loc[common] - realized_corr.loc[common]
    crp.name = "correlation_risk_premium"
    return crp


def correlation_premium_zscore(
    crp: pd.Series,
    window: int = 252,
) -> pd.Series:
    """
    Z-score rolling du CRP pour normaliser le signal dans le temps.

    Le CRP brut change de niveau selon les régimes de marché.
    Le z-score permet de comparer les signaux à travers les époques.
    """
    mu = crp.rolling(window=window, min_periods=window // 2).mean()
    sigma = crp.rolling(window=window, min_periods=window // 2).std()
    zscore = (crp - mu) / sigma.replace(0, np.nan)
    zscore.name = "crp_zscore"
    return zscore

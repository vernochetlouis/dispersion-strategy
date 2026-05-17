"""
Preprocessing : calcul des rendements, volatilité réalisée, covariance réalisée.

Toutes les mesures sont calculées en rendements log pour cohérence avec
la décomposition de variance (additivité des log-variances).
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional, Tuple

from config.settings import ANNUALIZATION_FACTOR, REALIZED_VOL_WINDOWS, REALIZED_CORR_WINDOWS


def compute_log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Rendements logarithmiques quotidiens."""
    return np.log(prices / prices.shift(1)).dropna(how="all")


def compute_simple_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Rendements simples quotidiens."""
    return prices.pct_change().dropna(how="all")


def realized_volatility(
    returns: pd.DataFrame,
    window: int = 21,
    annualize: bool = True,
) -> pd.DataFrame:
    """
    Volatilité réalisée rolling.

    RV_t = sqrt( (252/window) * sum_{i=t-window+1}^{t} r_i^2 )

    On utilise la somme des carrés (pas l'écart-type) pour être cohérent
    avec la littérature variance swap / realized variance.
    """
    rv_squared = (returns ** 2).rolling(window=window, min_periods=window).sum()
    if annualize:
        rv_squared = rv_squared * (ANNUALIZATION_FACTOR / window)
    return np.sqrt(rv_squared)


def realized_variance(
    returns: pd.DataFrame,
    window: int = 21,
    annualize: bool = True,
) -> pd.DataFrame:
    """Variance réalisée rolling (non annualisée par défaut pour les calculs internes)."""
    rv_sq = (returns ** 2).rolling(window=window, min_periods=window).sum()
    if annualize:
        rv_sq = rv_sq * (ANNUALIZATION_FACTOR / window)
    return rv_sq


def realized_covariance_matrix(
    returns: pd.DataFrame,
    window: int = 21,
    annualize: bool = True,
) -> Dict[pd.Timestamp, pd.DataFrame]:
    """
    Matrice de covariance réalisée rolling.

    Retourne un dict {date: cov_matrix} pour chaque date.
    Calculé comme la somme des produits extérieurs des rendements.

    Note : on retourne un dict plutôt qu'un Panel pour compatibilité pandas.
    Pour un usage en production, on utiliserait un tensor 3D numpy.
    """
    cov_matrices = {}
    cols = returns.columns
    values = returns.values
    dates = returns.index

    for i in range(window, len(returns)):
        window_returns = values[i - window:i]
        cov = window_returns.T @ window_returns / window
        if annualize:
            cov = cov * ANNUALIZATION_FACTOR
        cov_matrices[dates[i]] = pd.DataFrame(cov, index=cols, columns=cols)

    return cov_matrices


def realized_correlation_matrix(
    returns: pd.DataFrame,
    window: int = 21,
) -> Dict[pd.Timestamp, pd.DataFrame]:
    """
    Matrice de corrélation réalisée rolling.
    Dérivée de la covariance : corr_ij = cov_ij / (vol_i * vol_j).
    """
    corr_matrices = {}
    cols = returns.columns
    values = returns.values
    dates = returns.index

    for i in range(window, len(returns)):
        window_returns = values[i - window:i]
        cov = window_returns.T @ window_returns / window
        stds = np.sqrt(np.diag(cov))
        # Avoid division by zero
        stds = np.where(stds == 0, 1e-10, stds)
        corr = cov / np.outer(stds, stds)
        np.fill_diagonal(corr, 1.0)
        corr_matrices[dates[i]] = pd.DataFrame(corr, index=cols, columns=cols)

    return corr_matrices


def average_pairwise_correlation(
    returns: pd.DataFrame,
    window: int = 21,
) -> pd.Series:
    """
    Corrélation pairwise moyenne rolling.

    C'est LA métrique clé pour le signal de dispersion.
    ρ_avg = mean(ρ_ij) pour i ≠ j

    Calculé de manière vectorisée pour performance.
    """
    n_assets = returns.shape[1]
    if n_assets < 2:
        raise ValueError("Need at least 2 assets for pairwise correlation")

    # Rolling correlation via pandas (plus rapide que le calcul matriciel)
    rolling_corr = returns.rolling(window=window, min_periods=window).corr()

    # Extraire la moyenne des corrélations hors-diagonale
    avg_corr = pd.Series(index=returns.index, dtype=float)

    for date in returns.index[window - 1:]:
        try:
            corr_mat = rolling_corr.loc[date].values
            # Upper triangle sans diagonale
            mask = np.triu(np.ones_like(corr_mat, dtype=bool), k=1)
            avg_corr[date] = corr_mat[mask].mean()
        except (KeyError, ValueError):
            continue

    return avg_corr.dropna()


def average_pairwise_correlation_fast(
    returns: pd.DataFrame,
    window: int = 21,
) -> pd.Series:
    """
    Version rapide du calcul de corrélation pairwise moyenne.

    Utilise la relation : ρ_avg ≈ (σ²_portfolio - Σw²ᵢσ²ᵢ) / (Σᵢ≠ⱼ wᵢwⱼσᵢσⱼ)

    Ici on utilise des poids égaux (1/N) pour simplifier,
    ce qui donne une estimation non biaisée de la corrélation pairwise moyenne.
    """
    n = returns.shape[1]
    w = 1.0 / n

    # Variance du portefeuille equal-weight
    port_returns = returns.mean(axis=1)
    port_var = (port_returns ** 2).rolling(window=window, min_periods=window).sum()

    # Variances individuelles
    indiv_var = (returns ** 2).rolling(window=window, min_periods=window).sum()

    # Somme des w²ᵢσ²ᵢ
    weighted_var_sum = (w ** 2 * indiv_var).sum(axis=1)

    # Vols individuelles
    indiv_vol = np.sqrt(indiv_var)

    # Somme des wᵢwⱼσᵢσⱼ pour i≠j
    total_vol_product = (w * indiv_vol).sum(axis=1) ** 2 - (w ** 2 * indiv_var).sum(axis=1)

    # Corrélation moyenne implicite
    avg_corr = (port_var - weighted_var_sum) / total_vol_product.replace(0, np.nan)

    return avg_corr.clip(-1, 1).dropna()


def compute_all_realized_features(
    index_returns: pd.Series,
    sector_returns: pd.DataFrame,
) -> Dict[str, pd.DataFrame]:
    """
    Calcule toutes les features de volatilité/corrélation réalisée.

    Returns
    -------
    dict avec :
        "index_rv_{w}"   : realized vol de l'indice pour chaque fenêtre
        "sector_rv_{w}"  : realized vol des secteurs pour chaque fenêtre
        "avg_corr_{w}"   : corrélation pairwise moyenne pour chaque fenêtre
        "index_rvar_{w}" : realized variance de l'indice
        "sector_rvar_{w}": realized variance des secteurs
    """
    features = {}

    for w in REALIZED_VOL_WINDOWS:
        features[f"index_rv_{w}"] = realized_volatility(
            index_returns.to_frame(), window=w
        ).iloc[:, 0]
        features[f"sector_rv_{w}"] = realized_volatility(sector_returns, window=w)
        features[f"index_rvar_{w}"] = realized_variance(
            index_returns.to_frame(), window=w
        ).iloc[:, 0]
        features[f"sector_rvar_{w}"] = realized_variance(sector_returns, window=w)

    for w in REALIZED_CORR_WINDOWS:
        features[f"avg_corr_{w}"] = average_pairwise_correlation_fast(
            sector_returns, window=w
        )

    return features

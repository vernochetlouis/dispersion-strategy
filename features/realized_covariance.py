"""
Features de covariance / corrélation réalisée.

Ce module fournit des métriques complémentaires à celles de preprocessing/returns.py,
orientées signal (dispersion, concentration de corrélation, etc.).
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple


def dispersion_measure(
    index_rv: pd.Series,
    sector_rvs: pd.DataFrame,
    weights: Optional[Dict[str, float]] = None,
) -> pd.Series:
    """
    Mesure de dispersion = vol réalisée du basket - vol réalisée de l'indice.

    Quand la dispersion est élevée, les secteurs bougent de manière décorrélée.
    Quand elle est faible, tout bouge ensemble (corrélation élevée).

    En pur dispersion trade : on est long quand dispersion est cheap,
    short quand elle est chère (ie quand la corrélation implicite surestime
    la corrélation future).
    """
    if weights is None:
        # Equal weight
        n = sector_rvs.shape[1]
        w = np.ones(n) / n
    else:
        available = [c for c in sector_rvs.columns if c in weights]
        sector_rvs = sector_rvs[available]
        w = np.array([weights[c] for c in available])
        w = w / w.sum()

    # Vol du basket weighted = Σ wᵢ σᵢ (approximation upper bound)
    basket_vol = (sector_rvs * w).sum(axis=1)

    common = basket_vol.dropna().index.intersection(index_rv.dropna().index)
    disp = basket_vol.loc[common] - index_rv.loc[common]
    disp.name = "dispersion"
    return disp


def correlation_concentration(
    returns: pd.DataFrame,
    window: int = 63,
) -> pd.Series:
    """
    Mesure de concentration de corrélation via les eigenvalues.

    ratio = λ₁ / Σλᵢ (part du premier facteur)

    Quand ce ratio est élevé → les actifs sont très corrélés (1 facteur domine).
    Quand il est bas → les actifs sont diversifiés.

    Utile comme feature complémentaire pour le regime filter.
    """
    n_assets = returns.shape[1]
    dates = returns.index
    concentration = pd.Series(index=dates, dtype=float)

    for i in range(window, len(returns)):
        window_ret = returns.iloc[i - window:i].dropna(axis=1)
        if window_ret.shape[1] < 3:
            continue
        corr_mat = window_ret.corr().values
        try:
            eigenvalues = np.linalg.eigvalsh(corr_mat)
            eigenvalues = np.sort(eigenvalues)[::-1]
            eigenvalues = np.maximum(eigenvalues, 0)
            total = eigenvalues.sum()
            if total > 0:
                concentration.iloc[i] = eigenvalues[0] / total
        except np.linalg.LinAlgError:
            continue

    concentration.name = "corr_concentration"
    return concentration.dropna()


def realized_correlation_term_structure(
    returns: pd.DataFrame,
    windows: List[int] = [5, 21, 63, 126],
) -> pd.DataFrame:
    """
    Term structure de corrélation réalisée.

    Calcule la corrélation pairwise moyenne pour différentes fenêtres.
    La pente de cette term structure est informative :
    - Invertée (court terme > long terme) → stress récent
    - Pentue (long terme > court terme) → le stress est derrière
    """
    result = pd.DataFrame()

    for w in windows:
        n = returns.shape[1]
        rolling_corr = returns.rolling(window=w, min_periods=w).corr()

        avg_corr = pd.Series(index=returns.index, dtype=float)
        for date in returns.index[w - 1:]:
            try:
                corr_mat = rolling_corr.loc[date].values
                mask = np.triu(np.ones_like(corr_mat, dtype=bool), k=1)
                avg_corr[date] = corr_mat[mask].mean()
            except (KeyError, ValueError):
                continue

        result[f"corr_{w}d"] = avg_corr

    return result.dropna(how="all")


def cross_sector_correlation_matrix(
    sector_returns: pd.DataFrame,
    window: int = 63,
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Dernière matrice de corrélation inter-sectorielle et sa moyenne.

    Utile pour le diagnostic et pour identifier les paires de secteurs
    qui contribuent le plus au premium.
    """
    recent = sector_returns.iloc[-window:]
    corr_mat = recent.corr()

    # Moyenne hors diagonale
    mask = np.triu(np.ones_like(corr_mat, dtype=bool), k=1)
    avg = corr_mat.values[mask].mean()

    return corr_mat, pd.Series({"avg_cross_sector_corr": avg})

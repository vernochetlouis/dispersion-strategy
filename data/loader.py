"""
Data loader: download et cache des données marché via yfinance.

Données téléchargées :
- SPY (index proxy)
- VIX (implied vol de l'indice)
- 11 ETF sectoriels GICS (XLK, XLF, XLV, ...)

Limites de données (honnêteté) :
- Pas d'accès aux chaînes d'options → pas d'IV réelle par secteur
- Pas d'indice de corrélation implicite CBOE (KCJ/ICJ) via yfinance
- VIX comme seul proxy d'IV indice → approximation acceptable mais imparfaite
- Poids sectoriels statiques → en réalité ils évoluent dans le temps
- Certains ETF sectoriels (XLC, XLRE) n'existent que depuis 2018
  → l'univers est réduit avant cette date
"""

import os
import logging
from pathlib import Path
from typing import Dict, Optional

import pandas as pd
import yfinance as yf

from config.settings import (
    ALL_TICKERS,
    INDEX_TICKER,
    VIX_TICKER,
    SECTOR_ETFS,
    DATA_START,
    DATA_END,
    DATA_CACHE_DIR,
)

logger = logging.getLogger(__name__)


def _cache_path(filename: str) -> Path:
    path = Path(DATA_CACHE_DIR)
    path.mkdir(parents=True, exist_ok=True)
    return path / filename


def download_prices(
    start: str = DATA_START,
    end: str = DATA_END,
    use_cache: bool = True,
) -> pd.DataFrame:
    """
    Télécharge les prix ajustés (Close) pour tout l'univers.

    Returns
    -------
    pd.DataFrame
        Index = DatetimeIndex, colonnes = tickers, valeurs = prix Close ajustés.
    """
    cache_file = _cache_path("prices.csv")

    if use_cache and cache_file.exists():
        logger.info("Loading cached prices from %s", cache_file)
        df = pd.read_csv(cache_file, index_col=0, parse_dates=True)
        return df

    logger.info("Downloading prices for %d tickers...", len(ALL_TICKERS))
    raw = yf.download(ALL_TICKERS, start=start, end=end, auto_adjust=True)

    # yf.download retourne un MultiIndex si plusieurs tickers
    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw["Close"].copy()
    else:
        prices = raw[["Close"]].copy()
        prices.columns = ALL_TICKERS[:1]

    # Renommage propre
    prices.columns = [c.strip() if isinstance(c, str) else c for c in prices.columns]

    # Forward-fill puis drop des lignes entièrement NaN
    prices = prices.ffill().dropna(how="all")

    # Cache
    prices.to_csv(cache_file)
    logger.info("Prices cached to %s — shape %s", cache_file, prices.shape)

    return prices


def load_index_prices(prices: pd.DataFrame) -> pd.Series:
    """Extrait les prix de l'indice (SPY)."""
    return prices[INDEX_TICKER].dropna()


def load_sector_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """Extrait les prix des ETF sectoriels disponibles."""
    sector_tickers = list(SECTOR_ETFS.values())
    available = [t for t in sector_tickers if t in prices.columns]
    missing = set(sector_tickers) - set(available)
    if missing:
        logger.warning("Sector ETFs not available in data: %s", missing)
    return prices[available].dropna(how="all")


def load_vix(prices: pd.DataFrame) -> pd.Series:
    """Extrait le VIX. Le VIX est en points (ex: 20 = 20%)."""
    return prices[VIX_TICKER].dropna()


def get_sector_ticker_map() -> Dict[str, str]:
    """Retourne le mapping sector name → ticker."""
    return SECTOR_ETFS.copy()


def get_available_date_range(prices: pd.DataFrame) -> Dict[str, pd.Timestamp]:
    """
    Retourne la date range effective par ticker (début des données non-NaN).
    Utile pour savoir quand chaque ETF sectoriel est disponible.
    """
    ranges = {}
    for col in prices.columns:
        valid = prices[col].dropna()
        if len(valid) > 0:
            ranges[col] = {"start": valid.index[0], "end": valid.index[-1]}
    return ranges


def build_dataset(use_cache: bool = True) -> Dict[str, pd.DataFrame]:
    """
    Point d'entrée principal : construit le dataset complet.

    Returns
    -------
    dict avec clés :
        "prices"  : DataFrame de tous les prix
        "index"   : Series des prix SPY
        "sectors" : DataFrame des prix sectoriels
        "vix"     : Series du VIX
    """
    prices = download_prices(use_cache=use_cache)

    dataset = {
        "prices": prices,
        "index": load_index_prices(prices),
        "sectors": load_sector_prices(prices),
        "vix": load_vix(prices),
    }

    logger.info(
        "Dataset built — index: %d obs, sectors: %s, VIX: %d obs",
        len(dataset["index"]),
        dataset["sectors"].shape,
        len(dataset["vix"]),
    )

    return dataset

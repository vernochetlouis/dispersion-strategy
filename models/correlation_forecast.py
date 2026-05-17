"""
Forecast de corrélation réalisée future.

Implémente 3 approches :
1. HAR-RV (Heterogeneous Autoregressive) — modèle principal
2. EWMA (Exponentially Weighted Moving Average) — baseline simple
3. Shrinkage forecast — robuste aux petits échantillons

Le modèle HAR-RV est retenu comme modèle principal car :
- Capture la mémoire longue de la corrélation (daily, weekly, monthly)
- Estimable avec OLS → robuste, pas de convergence numérique
- Bien documenté dans la littérature (Corsi 2009, Bollerslev et al.)
- Interprétable (poids des différents horizons)

DCC-GARCH n'est PAS implémenté comme modèle principal car :
- Problèmes de convergence fréquents en grande dimension
- Computationnellement lourd pour 11 secteurs
- Le gain marginal vs HAR est faible pour notre usage

=== IMPORTANT : ce qu'on forecast ===
On forecast la corrélation pairwise MOYENNE des secteurs sur les 21 prochains jours.
Ce n'est PAS un forecast de la matrice complète — juste du scalaire ρ_avg.
C'est suffisant pour le signal de dispersion.
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional, Tuple
from dataclasses import dataclass
import logging

from config.settings import HAR_CONFIG

logger = logging.getLogger(__name__)


@dataclass
class ForecastResult:
    """Résultat d'un forecast de corrélation."""
    forecast: pd.Series        # valeurs forecasted
    realized: pd.Series        # valeurs réalisées (pour évaluation)
    residuals: pd.Series       # erreurs de forecast
    model_name: str
    r_squared: float           # R² out-of-sample
    rmse: float                # RMSE
    mae: float                 # MAE
    bias: float                # biais moyen


class HARCorrelationForecast:
    """
    Modèle HAR-RV pour le forecast de corrélation réalisée moyenne.

    HAR-RV(1,5,22) :
        ρ_{t+h} = β₀ + β₁·ρ_t^(1d) + β₂·ρ_t^(5d) + β₃·ρ_t^(22d) + ε

    où ρ_t^(w) = moyenne de ρ sur les w derniers jours.

    On ajoute optionnellement :
    - VIX level comme feature exogène (corrélation spike souvent liée au VIX)
    - Volatilité de la corrélation (vol-of-corr) comme feature de dispersion
    """

    def __init__(
        self,
        windows: Tuple[int, int, int] = HAR_CONFIG.windows,
        forecast_horizon: int = HAR_CONFIG.forecast_horizon,
        train_window: int = HAR_CONFIG.train_window,
        min_obs: int = HAR_CONFIG.min_obs,
        include_vix: bool = True,
        include_vol_of_corr: bool = True,
    ):
        self.windows = windows
        self.forecast_horizon = forecast_horizon
        self.train_window = train_window
        self.min_obs = min_obs
        self.include_vix = include_vix
        self.include_vol_of_corr = include_vol_of_corr
        self.coefficients_ = None

    def _build_features(
        self,
        avg_corr: pd.Series,
        vix: Optional[pd.Series] = None,
    ) -> pd.DataFrame:
        """Construit les features HAR à partir de la corrélation réalisée."""
        features = pd.DataFrame(index=avg_corr.index)

        for w in self.windows:
            features[f"corr_{w}d"] = avg_corr.rolling(window=w, min_periods=w).mean()

        if self.include_vol_of_corr:
            features["vol_of_corr"] = avg_corr.rolling(window=22, min_periods=22).std()

        if self.include_vix and vix is not None:
            common = features.index.intersection(vix.index)
            features = features.loc[common]
            features["vix_level"] = vix.loc[common] / 100.0  # normaliser

        return features.dropna()

    def _build_target(
        self,
        avg_corr: pd.Series,
        horizon: int,
    ) -> pd.Series:
        """Target = corrélation moyenne réalisée sur les h prochains jours."""
        target = avg_corr.rolling(window=horizon, min_periods=horizon).mean().shift(-horizon)
        target.name = "target_corr"
        return target

    def fit_predict_rolling(
        self,
        avg_corr: pd.Series,
        vix: Optional[pd.Series] = None,
    ) -> ForecastResult:
        """
        Walk-forward rolling forecast.

        À chaque date t :
        1. Estime le modèle sur [t - train_window, t]
        2. Forecast ρ_{t+h}
        3. Compare au réalisé

        Returns
        -------
        ForecastResult avec les séries de forecast et métriques.
        """
        features = self._build_features(avg_corr, vix)
        target = self._build_target(avg_corr, self.forecast_horizon)

        # Aligner features et target
        common = features.dropna().index.intersection(target.dropna().index)
        features = features.loc[common]
        target = target.loc[common]

        X = features.values
        y = target.values

        forecasts = pd.Series(index=common, dtype=float)
        all_coeffs = []

        for i in range(self.train_window, len(common)):
            # Fenêtre d'entraînement
            train_start = max(0, i - self.train_window)
            X_train = X[train_start:i]
            y_train = y[train_start:i]

            # Retirer les NaN du train
            valid = ~(np.isnan(X_train).any(axis=1) | np.isnan(y_train))
            X_train = X_train[valid]
            y_train = y_train[valid]

            if len(y_train) < self.min_obs:
                continue

            # OLS avec intercept
            X_train_c = np.column_stack([np.ones(len(X_train)), X_train])
            try:
                beta = np.linalg.lstsq(X_train_c, y_train, rcond=None)[0]
            except np.linalg.LinAlgError:
                continue

            # Forecast
            x_pred = np.concatenate([[1.0], X[i]])
            forecasts.iloc[i] = x_pred @ beta
            all_coeffs.append(beta)

        # Clean
        forecasts = forecasts.dropna()
        realized = target.loc[forecasts.index]
        residuals = realized - forecasts

        # Clip forecasts to [0, 1] (corrélation)
        forecasts = forecasts.clip(0, 1)

        # Métriques
        valid_mask = ~(residuals.isna())
        res_valid = residuals[valid_mask]

        ss_res = (res_valid ** 2).sum()
        ss_tot = ((realized[valid_mask] - realized[valid_mask].mean()) ** 2).sum()
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0

        # Stocker les coefficients moyens
        if all_coeffs:
            self.coefficients_ = np.mean(all_coeffs, axis=0)

        return ForecastResult(
            forecast=forecasts,
            realized=realized,
            residuals=residuals,
            model_name="HAR-RV Correlation",
            r_squared=r2,
            rmse=np.sqrt((res_valid ** 2).mean()),
            mae=res_valid.abs().mean(),
            bias=res_valid.mean(),
        )


class EWMACorrelationForecast:
    """
    Baseline simple : EWMA de la corrélation réalisée comme forecast.

    Le forecast naïf est : E[ρ_{t+h}] = EWMA(ρ_t, λ)

    C'est le benchmark à battre. Si le HAR ne bat pas l'EWMA,
    il n'y a pas de valeur ajoutée dans la complexité.
    """

    def __init__(
        self,
        halflife: int = 42,
        forecast_horizon: int = 21,
        train_window: int = 504,
    ):
        self.halflife = halflife
        self.forecast_horizon = forecast_horizon
        self.train_window = train_window

    def fit_predict(
        self,
        avg_corr: pd.Series,
    ) -> ForecastResult:
        """Forecast EWMA simple."""
        forecasts = avg_corr.ewm(halflife=self.halflife).mean()
        target = avg_corr.rolling(
            window=self.forecast_horizon,
            min_periods=self.forecast_horizon,
        ).mean().shift(-self.forecast_horizon)

        common = forecasts.dropna().index.intersection(target.dropna().index)
        forecasts = forecasts.loc[common].iloc[self.train_window:]
        realized = target.loc[forecasts.index]
        residuals = realized - forecasts

        valid = ~residuals.isna()
        res_valid = residuals[valid]
        ss_res = (res_valid ** 2).sum()
        ss_tot = ((realized[valid] - realized[valid].mean()) ** 2).sum()
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0

        return ForecastResult(
            forecast=forecasts,
            realized=realized,
            residuals=residuals,
            model_name="EWMA Correlation",
            r_squared=r2,
            rmse=np.sqrt((res_valid ** 2).mean()),
            mae=res_valid.abs().mean(),
            bias=res_valid.mean(),
        )


class ShrinkageCorrelationForecast:
    """
    Forecast par shrinkage vers la moyenne.

    ρ_forecast = λ · ρ_rolling + (1-λ) · ρ_long_term

    λ est calibré pour minimiser l'erreur de forecast rolling.
    C'est une approche robuste qui évite l'overfitting.
    """

    def __init__(
        self,
        short_window: int = 21,
        long_window: int = 252,
        forecast_horizon: int = 21,
        train_window: int = 504,
    ):
        self.short_window = short_window
        self.long_window = long_window
        self.forecast_horizon = forecast_horizon
        self.train_window = train_window
        self.optimal_lambda_ = None

    def fit_predict(
        self,
        avg_corr: pd.Series,
    ) -> ForecastResult:
        """Forecast avec shrinkage calibré."""
        short_avg = avg_corr.rolling(self.short_window, min_periods=self.short_window).mean()
        long_avg = avg_corr.rolling(self.long_window, min_periods=self.long_window).mean()
        target = avg_corr.rolling(
            self.forecast_horizon, min_periods=self.forecast_horizon
        ).mean().shift(-self.forecast_horizon)

        common = short_avg.dropna().index.intersection(
            long_avg.dropna().index
        ).intersection(target.dropna().index)

        short_avg = short_avg.loc[common]
        long_avg = long_avg.loc[common]
        target = target.loc[common]

        # Calibration de lambda par grid search sur le train set
        train_end = min(self.train_window, len(common) // 2)
        best_lambda = 0.5
        best_rmse = np.inf

        for lam in np.linspace(0.1, 0.9, 17):
            forecast_train = lam * short_avg.iloc[:train_end] + (1 - lam) * long_avg.iloc[:train_end]
            target_train = target.iloc[:train_end]
            rmse = np.sqrt(((forecast_train - target_train) ** 2).mean())
            if rmse < best_rmse:
                best_rmse = rmse
                best_lambda = lam

        self.optimal_lambda_ = best_lambda

        # Forecast sur tout le dataset
        forecasts = best_lambda * short_avg + (1 - best_lambda) * long_avg
        forecasts = forecasts.iloc[train_end:]
        realized = target.loc[forecasts.index]
        residuals = realized - forecasts

        valid = ~residuals.isna()
        res_valid = residuals[valid]
        ss_res = (res_valid ** 2).sum()
        ss_tot = ((realized[valid] - realized[valid].mean()) ** 2).sum()
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0

        return ForecastResult(
            forecast=forecasts,
            realized=realized,
            residuals=residuals,
            model_name=f"Shrinkage (λ={best_lambda:.2f})",
            r_squared=r2,
            rmse=np.sqrt((res_valid ** 2).mean()),
            mae=res_valid.abs().mean(),
            bias=res_valid.mean(),
        )


def compare_forecasts(
    avg_corr: pd.Series,
    vix: Optional[pd.Series] = None,
) -> Dict[str, ForecastResult]:
    """
    Compare les 3 modèles de forecast et retourne les résultats.

    Returns
    -------
    dict : {model_name: ForecastResult}
    """
    results = {}

    # HAR-RV (modèle principal)
    har = HARCorrelationForecast()
    results["HAR-RV"] = har.fit_predict_rolling(avg_corr, vix)

    # EWMA (baseline)
    ewma = EWMACorrelationForecast()
    results["EWMA"] = ewma.fit_predict(avg_corr)

    # Shrinkage
    shrink = ShrinkageCorrelationForecast()
    results["Shrinkage"] = shrink.fit_predict(avg_corr)

    # Log comparaison
    logger.info("=== Forecast Comparison ===")
    for name, res in results.items():
        logger.info(
            "%s — R²=%.4f, RMSE=%.4f, MAE=%.4f, Bias=%.4f",
            name, res.r_squared, res.rmse, res.mae, res.bias,
        )

    return results

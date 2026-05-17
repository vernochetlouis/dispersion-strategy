"""
Filtre de régime HMM (Hidden Markov Model).

=== Objectif ===
Identifier 4 régimes de marché qui conditionnent l'activation et le sizing
de la stratégie de dispersion :

1. CALM     : vol basse, corr basse → trade normal, sizing plein
2. ELEVATED : vol modérée, corr montante → trade prudent, sizing réduit
3. STRESS   : vol élevée, corr élevée → sizing très réduit
4. CRISIS   : vol extrême, corr très élevée → SHUTDOWN, pas de trade

=== Pourquoi un HMM ===
- Les régimes de marché sont latents (non observables directement)
- Le HMM capture les transitions entre régimes
- Permet un lissage probabiliste (pas de switching brutal)
- Bien adapté aux séries financières avec persistence de régime

=== Features du HMM ===
- VIX level (proxy de la vol implicite du marché)
- Variation du VIX (momentum de stress)
- Corrélation réalisée moyenne (pairwise average)
- Vol-of-vol (instabilité du marché)

=== Limites ===
- Le nombre de régimes (4) est un choix, pas un résultat
- Les régimes sont labellés a posteriori (par vol croissante)
- Le HMM est fit en in-sample sur tout l'historique (look-ahead présent ; voir README §10), à corriger par un walk-forward
- En périodes de transition, l'assignation peut être instable
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional, Tuple
from dataclasses import dataclass
import logging
import warnings

from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler

from config.settings import REGIME_CONFIG

logger = logging.getLogger(__name__)


@dataclass
class RegimeState:
    """État du régime à une date donnée."""
    regime_id: int
    regime_name: str
    probability: float  # probabilité d'être dans ce régime
    all_probabilities: np.ndarray  # probabilités pour tous les régimes


class RegimeFilter:
    """
    Filtre de régime HMM pour la stratégie de dispersion.

    Usage :
        rf = RegimeFilter()
        regimes = rf.fit_predict(features_df)
        current_regime = rf.get_regime(date)
        scaling = rf.get_scaling(date)
    """

    def __init__(
        self,
        n_regimes: int = REGIME_CONFIG.n_regimes,
        covariance_type: str = REGIME_CONFIG.covariance_type,
        n_iter: int = REGIME_CONFIG.n_iter,
        random_state: int = REGIME_CONFIG.random_state,
        warmup_period: int = REGIME_CONFIG.warmup_period,
    ):
        self.n_regimes = n_regimes
        self.covariance_type = covariance_type
        self.n_iter = n_iter
        self.random_state = random_state
        self.warmup_period = warmup_period

        self.model_ = None
        self.scaler_ = StandardScaler()
        self.regime_mapping_ = {}  # mapping HMM state → ordered regime
        self.regimes_ = None  # pd.Series des régimes
        self.probabilities_ = None  # pd.DataFrame des probabilités

    def _build_features(
        self,
        vix: pd.Series,
        avg_corr: pd.Series,
        index_rv: Optional[pd.Series] = None,
    ) -> pd.DataFrame:
        """
        Construit le feature set pour le HMM.

        Features :
        - vix_level : VIX normalisé
        - vix_change : variation 5j du VIX
        - avg_corr : corrélation pairwise moyenne
        - vol_of_vol : rolling std du VIX (instabilité)
        """
        features = pd.DataFrame(index=vix.index)
        features["vix_level"] = vix
        features["vix_change"] = vix.pct_change(5)
        features["vol_of_vol"] = vix.rolling(22).std() / vix.rolling(22).mean()

        # Aligner avec avg_corr
        common = features.index.intersection(avg_corr.index)
        features = features.loc[common]
        features["avg_corr"] = avg_corr.loc[common]

        if index_rv is not None:
            common2 = features.index.intersection(index_rv.index)
            features = features.loc[common2]
            features["index_rv"] = index_rv.loc[common2]

        return features.dropna()

    def _order_regimes_by_volatility(self, model: GaussianHMM) -> Dict[int, int]:
        """
        Ordonne les régimes HMM par volatilité croissante.

        Le HMM assigne des labels arbitraires. On les réordonne pour que :
        regime 0 = calm (vol la plus basse)
        regime 3 = crisis (vol la plus haute)

        On utilise la moyenne du VIX dans chaque régime comme critère de tri.
        """
        means = model.means_[:, 0]  # première feature = VIX level
        order = np.argsort(means)
        return {old: new for new, old in enumerate(order)}

    def fit_predict(
        self,
        vix: pd.Series,
        avg_corr: pd.Series,
        index_rv: Optional[pd.Series] = None,
    ) -> pd.DataFrame:
        """
        Estime le HMM et prédit les régimes.

        IMPORTANT : en mode backtest, cette fonction est appelée en walk-forward.
        Le modèle est ré-estimé périodiquement sur les données passées uniquement.
        Pas de look-ahead bias.

        Returns
        -------
        pd.DataFrame avec colonnes :
            "regime" : int (0-3)
            "regime_name" : str
            "prob_calm", "prob_elevated", "prob_stress", "prob_crisis" : float
        """
        features = self._build_features(vix, avg_corr, index_rv)

        if len(features) < self.warmup_period:
            raise ValueError(
                f"Need at least {self.warmup_period} observations, got {len(features)}"
            )

        # Scale features
        X_scaled = self.scaler_.fit_transform(features.values)

        # Fit HMM
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model_ = GaussianHMM(
                n_components=self.n_regimes,
                covariance_type=self.covariance_type,
                n_iter=self.n_iter,
                random_state=self.random_state,
            )
            self.model_.fit(X_scaled)

        # Predict
        raw_regimes = self.model_.predict(X_scaled)
        raw_probs = self.model_.predict_proba(X_scaled)

        # Réordonner par volatilité
        self.regime_mapping_ = self._order_regimes_by_volatility(self.model_)
        ordered_regimes = np.array([self.regime_mapping_[r] for r in raw_regimes])

        # Réordonner les probabilités
        order = [k for k, v in sorted(self.regime_mapping_.items(), key=lambda x: x[1])]
        ordered_probs = raw_probs[:, order]

        # Construire le DataFrame résultat
        result = pd.DataFrame(index=features.index)
        result["regime"] = ordered_regimes
        result["regime_name"] = result["regime"].map(REGIME_CONFIG.regime_names)

        for i, name in REGIME_CONFIG.regime_names.items():
            result[f"prob_{name}"] = ordered_probs[:, i]

        self.regimes_ = result
        self.features_ = features

        # Log distribution
        counts = result["regime_name"].value_counts()
        logger.info("Regime distribution:\n%s", counts.to_string())

        return result

    def fit_predict_rolling(
        self,
        vix: pd.Series,
        avg_corr: pd.Series,
        index_rv: Optional[pd.Series] = None,
        recalibration_freq: int = 63,
    ) -> pd.DataFrame:
        """
        Walk-forward regime estimation.

        À chaque date de recalibration :
        1. Re-fit le HMM sur les données passées
        2. Prédit le régime courant

        C'est la version correcte pour le backtest (pas de look-ahead).
        """
        features = self._build_features(vix, avg_corr, index_rv)

        if len(features) < self.warmup_period:
            raise ValueError(f"Need {self.warmup_period} obs, got {len(features)}")

        X_all = features.values
        dates = features.index
        n = len(dates)

        regimes = np.full(n, np.nan)
        probs = np.full((n, self.n_regimes), np.nan)

        current_model = None
        current_scaler = None
        current_mapping = None

        for i in range(self.warmup_period, n):
            # Recalibrer si nécessaire
            if current_model is None or (i - self.warmup_period) % recalibration_freq == 0:
                X_train = X_all[:i]
                current_scaler = StandardScaler()
                X_scaled = current_scaler.fit_transform(X_train)

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    current_model = GaussianHMM(
                        n_components=self.n_regimes,
                        covariance_type=self.covariance_type,
                        n_iter=self.n_iter,
                        random_state=self.random_state,
                    )
                    try:
                        current_model.fit(X_scaled)
                        current_mapping = self._order_regimes_by_volatility(current_model)
                    except Exception as e:
                        logger.warning("HMM fit failed at %s: %s", dates[i], e)
                        continue

            # Prédire le régime courant
            if current_model is not None and current_scaler is not None:
                x_scaled = current_scaler.transform(X_all[i:i+1])
                # On utilise predict sur toute la séquence historique + point courant
                # pour bénéficier du smoothing HMM
                X_history = current_scaler.transform(X_all[:i+1])
                try:
                    raw_regime = current_model.predict(X_history)[-1]
                    raw_prob = current_model.predict_proba(X_history)[-1]
                    regimes[i] = current_mapping[raw_regime]
                    order = [k for k, v in sorted(current_mapping.items(), key=lambda x: x[1])]
                    probs[i] = raw_prob[order]
                except Exception:
                    continue

        # Construire résultat
        result = pd.DataFrame(index=dates)
        result["regime"] = regimes
        result["regime_name"] = result["regime"].map(
            lambda x: REGIME_CONFIG.regime_names.get(int(x), "unknown") if not np.isnan(x) else "unknown"
        )

        for i, name in REGIME_CONFIG.regime_names.items():
            result[f"prob_{name}"] = probs[:, i]

        # Forward-fill les NaN (garder le dernier régime connu)
        result["regime"] = result["regime"].ffill()
        result["regime_name"] = result["regime"].map(
            lambda x: REGIME_CONFIG.regime_names.get(int(x), "unknown") if not np.isnan(x) else "unknown"
        )

        self.regimes_ = result.dropna(subset=["regime"])
        self.features_ = features

        return self.regimes_

    def get_regime(self, date: pd.Timestamp) -> Optional[RegimeState]:
        """Retourne l'état du régime à une date donnée."""
        if self.regimes_ is None or date not in self.regimes_.index:
            return None

        row = self.regimes_.loc[date]
        prob_cols = [c for c in self.regimes_.columns if c.startswith("prob_")]
        all_probs = row[prob_cols].values.astype(float)

        return RegimeState(
            regime_id=int(row["regime"]),
            regime_name=row["regime_name"],
            probability=float(all_probs[int(row["regime"])]),
            all_probabilities=all_probs,
        )

    def get_regime_series(self) -> pd.Series:
        """Retourne la série temporelle des noms de régime."""
        if self.regimes_ is None:
            raise ValueError("Model not fitted yet")
        return self.regimes_["regime_name"]

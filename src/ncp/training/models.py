"""Linhas de base. Todas expõem fit(X, y, sample_weight) e predict_up(X) -> P(alta)."""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from ncp.config import get_settings


class ConstantRate:
    """Sempre prevê a proporção (ponderada) de altas do treino."""

    def fit(self, X: pd.DataFrame, y: np.ndarray, sample_weight: np.ndarray):
        self.p_ = float(np.average(y, weights=sample_weight))
        return self

    def predict_up(self, X: pd.DataFrame) -> np.ndarray:
        return np.full(len(X), self.p_)


class Persistence:
    """P(alta | o último candle foi de alta) e P(alta | não foi), estimadas no treino."""

    def fit(self, X: pd.DataFrame, y: np.ndarray, sample_weight: np.ndarray):
        last_up = X["bullish"].to_numpy() == 1
        self.p_up_ = float(np.average(y[last_up], weights=sample_weight[last_up]))
        self.p_not_up_ = float(np.average(y[~last_up], weights=sample_weight[~last_up]))
        return self

    def predict_up(self, X: pd.DataFrame) -> np.ndarray:
        return np.where(X["bullish"].to_numpy() == 1, self.p_up_, self.p_not_up_)


class SklearnLike:
    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X: pd.DataFrame, y: np.ndarray, sample_weight: np.ndarray):
        self.estimator.fit(X, y, sample_weight=sample_weight)
        return self

    def predict_up(self, X: pd.DataFrame) -> np.ndarray:
        return self.estimator.predict_proba(X)[:, 1]


def make_model(name: str):
    params = get_settings()["models"]
    if name == "taxa_constante":
        return ConstantRate()
    if name == "persistencia":
        return Persistence()
    if name == "random_forest":
        return SklearnLike(RandomForestClassifier(n_jobs=-2, **params["random_forest"]))
    if name == "lightgbm":
        return SklearnLike(lgb.LGBMClassifier(**params["lightgbm"]))
    raise ValueError(name)


NAIVE_MODELS = ["taxa_constante", "persistencia"]
TREE_MODELS = ["random_forest", "lightgbm"]
ALL_MODELS = NAIVE_MODELS + TREE_MODELS

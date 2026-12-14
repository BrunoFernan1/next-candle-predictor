"""Linhas de base. Todas expõem fit(X, y, sample_weight) e predict_up(X) -> P(alta). As regras simples também dizem todas
as probabilidades que podem dar (`possible_probs`): o app avisa quando elas só apontam para um lado.

Alvos com classes ou quantis (ncp.features.target) usam os modelos de `make_model(nome, alvo)`, que
expõem predict_matrix(X) -> uma coluna por classe (P) ou por quantil (valor previsto). Modelos
ingênuos que leem colunas fora das features (referências `aux_*`) as declaram em `columns`.
"""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import QuantileRegressor

from ncp.config import get_settings
from ncp.features.target import AUX_LAST, AUX_MEAN, CLASSES, aux_hour_column, aux_mean_column


class ConstantRate:
    """Sempre prevê a proporção (ponderada) de altas do treino."""

    def fit(self, X: pd.DataFrame, y: np.ndarray, sample_weight: np.ndarray):
        self.p_ = float(np.average(y, weights=sample_weight))
        return self

    def predict_up(self, X: pd.DataFrame) -> np.ndarray:
        return np.full(len(X), self.p_)

    def possible_probs(self) -> list[float]:
        return [self.p_]


class Persistence:
    """P(alta | o último candle foi de alta) e P(alta | não foi), estimadas no treino."""

    def fit(self, X: pd.DataFrame, y: np.ndarray, sample_weight: np.ndarray):
        last_up = X["bullish"].to_numpy() == 1
        self.p_up_ = float(np.average(y[last_up], weights=sample_weight[last_up]))
        self.p_not_up_ = float(np.average(y[~last_up], weights=sample_weight[~last_up]))
        return self

    def predict_up(self, X: pd.DataFrame) -> np.ndarray:
        return np.where(X["bullish"].to_numpy() == 1, self.p_up_, self.p_not_up_)

    def possible_probs(self) -> list[float]:
        return [self.p_up_, self.p_not_up_]


class SklearnLike:
    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X: pd.DataFrame, y: np.ndarray, sample_weight: np.ndarray):
        self.estimator.fit(X, y, sample_weight=sample_weight)
        return self

    def predict_up(self, X: pd.DataFrame) -> np.ndarray:
        return self.estimator.predict_proba(X)[:, 1]


# ---------------------------------------------------------------- classes (0 = baixa, 1 = neutro, 2 = alta)
def class_rates(y: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return np.bincount(y.astype(int), weights=weights, minlength=len(CLASSES)) / weights.sum()


class ClassRates:
    """Sempre prevê as proporções (ponderadas) das classes no treino."""
    columns = []

    def fit(self, X: pd.DataFrame, y: np.ndarray, sample_weight: np.ndarray):
        self.p_ = class_rates(y, sample_weight)
        return self

    def predict_matrix(self, X: pd.DataFrame) -> np.ndarray:
        return np.tile(self.p_, (len(X), 1))


class ClassPersistence:
    """Proporções das classes no treino, separadas por o último candle ter sido de alta ou não."""
    columns = ["bullish"]

    def fit(self, X: pd.DataFrame, y: np.ndarray, sample_weight: np.ndarray):
        last_up = X["bullish"].to_numpy() == 1
        self.p_up_ = class_rates(y[last_up], sample_weight[last_up])
        self.p_not_up_ = class_rates(y[~last_up], sample_weight[~last_up])
        return self

    def predict_matrix(self, X: pd.DataFrame) -> np.ndarray:
        return np.where((X["bullish"].to_numpy() == 1)[:, None], self.p_up_, self.p_not_up_)


class SklearnClasses:
    """Classificador com predict_proba; classes ausentes no treino ficam com probabilidade 0."""

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X: pd.DataFrame, y: np.ndarray, sample_weight: np.ndarray):
        self.estimator.fit(X, y.astype(int), sample_weight=sample_weight)
        return self

    def predict_matrix(self, X: pd.DataFrame) -> np.ndarray:
        out = np.zeros((len(X), len(CLASSES)))
        out[:, self.estimator.classes_.astype(int)] = self.estimator.predict_proba(X)
        return out


# ---------------------------------------------------------------- quantis
def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Menor valor cujo peso acumulado alcança a fração q do peso total."""
    order = np.argsort(values)
    cum = np.cumsum(weights[order])
    return float(values[order][np.searchsorted(cum, q * cum[-1])])


class ConstantQuantiles:
    """Sempre prevê os quantis (ponderados) do alvo no treino."""
    columns = []

    def __init__(self, quantiles):
        self.quantiles = quantiles

    def fit(self, X: pd.DataFrame, y: np.ndarray, sample_weight: np.ndarray):
        self.q_ = np.array([weighted_quantile(y, sample_weight, q) for q in self.quantiles])
        return self

    def predict_matrix(self, X: pd.DataFrame) -> np.ndarray:
        return np.tile(self.q_, (len(X), 1))


class ScaledQuantiles:
    """Referência de amplitude até t x quantis (ponderados) de alvo / referência no treino."""

    def __init__(self, quantiles, reference: str):
        self.quantiles, self.columns = quantiles, [reference]

    def fit(self, X: pd.DataFrame, y: np.ndarray, sample_weight: np.ndarray):
        ref = X[self.columns[0]].to_numpy()
        ok = ref > 0
        ratio = y[ok] / ref[ok]
        self.c_ = np.array([weighted_quantile(ratio, sample_weight[ok], q) for q in self.quantiles])
        return self

    def predict_matrix(self, X: pd.DataFrame) -> np.ndarray:
        return np.outer(X[self.columns[0]].to_numpy(), self.c_)


class LightGBMQuantiles:
    """Um LGBMRegressor (objective="quantile") por quantil; cada linha é ordenada para os quantis
    previstos não se cruzarem."""

    def __init__(self, quantiles, params: dict):
        self.quantiles, self.params = quantiles, params

    def fit(self, X: pd.DataFrame, y: np.ndarray, sample_weight: np.ndarray):
        self.models_ = [lgb.LGBMRegressor(objective="quantile", alpha=q, **self.params)
                        .fit(X, y, sample_weight=sample_weight) for q in self.quantiles]
        return self

    def predict_matrix(self, X: pd.DataFrame) -> np.ndarray:
        return np.sort(np.column_stack([m.predict(X) for m in self.models_]), axis=1)

    @property
    def feature_importances_(self) -> np.ndarray:
        return np.sum([m.feature_importances_ for m in self.models_], axis=0)


class ScaledLightGBM(LightGBMQuantiles):
    """`correcao_media` (aprovado em 2026-12-14, GOLD D1): LightGBM de alvo / referência de amplitude até t, com a
    previsão multiplicada de volta pela referência. Sem nenhuma árvore é igual ao ScaledQuantiles (o LightGBM parte do
    quantil do treino), então as árvores só aprendem correções do método simples. A referência não é feature."""

    def __init__(self, quantiles, reference: str, params: dict):
        super().__init__(quantiles, params)
        self.columns = [reference]

    def fit(self, X: pd.DataFrame, y: np.ndarray, sample_weight: np.ndarray):
        ref = X[self.columns[0]].to_numpy()
        ok = ref > 0
        return super().fit(X.drop(columns=self.columns)[ok], y[ok] / ref[ok], sample_weight[ok])

    def predict_matrix(self, X: pd.DataFrame) -> np.ndarray:
        return super().predict_matrix(X.drop(columns=self.columns)) * X[self.columns[0]].to_numpy()[:, None]


class LinearQuantiles:
    """`media_3_prazos` (aprovado em 2026-12-14, GOLD D1): regressão quantílica linear, sem penalidade, sobre as
    amplitudes médias de alguns prazos (`mean_windows` do alvo; GOLD: 1, 5 e 20 dias). Ignora as features."""

    def __init__(self, quantiles, columns: list[str]):
        if not columns:
            raise ValueError("media_3_prazos precisa de mean_windows no alvo")
        self.quantiles, self.columns = quantiles, columns

    def fit(self, X: pd.DataFrame, y: np.ndarray, sample_weight: np.ndarray):
        self.models_ = [QuantileRegressor(quantile=q, alpha=0, solver="highs")
                        .fit(X[self.columns], y, sample_weight=sample_weight) for q in self.quantiles]
        return self

    def predict_matrix(self, X: pd.DataFrame) -> np.ndarray:
        return np.sort(np.column_stack([m.predict(X[self.columns]) for m in self.models_]), axis=1)


def make_model(name: str, target=None, output=None):
    """Modelo `name` para o tipo do alvo (padrão: binário, o alvo do champion). `output`: a saída do
    alvo que o modelo prevê (a linha de base sazonal depende do horizonte)."""
    params = get_settings()["models"]
    kind = "binario" if target is None else target.kind
    if kind == "classes":
        models = {"taxa_constante": ClassRates, "persistencia": ClassPersistence,
                  "random_forest": lambda: SklearnClasses(RandomForestClassifier(n_jobs=-2, **params["random_forest"])),
                  "lightgbm": lambda: SklearnClasses(lgb.LGBMClassifier(**params["lightgbm"]))}
        if name in models:
            return models[name]()
        raise ValueError(f"{name} não serve para alvos com classes (válidos: {list(models)})")
    if kind == "quantis":
        q = target.quantiles
        models = {"quantil_constante": lambda: ConstantQuantiles(q),
                  "amplitude_anterior": lambda: ScaledQuantiles(q, AUX_LAST),
                  "amplitude_media": lambda: ScaledQuantiles(q, AUX_MEAN),
                  "amplitude_hora": lambda: ScaledQuantiles(q, aux_hour_column(target.horizon_of(output))),
                  "lightgbm": lambda: LightGBMQuantiles(q, params["lightgbm"]),
                  "media_3_prazos": lambda: LinearQuantiles(q, [aux_mean_column(w) for w in target.mean_windows]),
                  "correcao_media": lambda: ScaledLightGBM(q, AUX_MEAN, params["correcao_media"])}
        if name == "amplitude_hora" and not target.seasonal_days:
            raise ValueError(f"{target.name}: amplitude_hora precisa de seasonal_window_days no alvo")
        if name in models:
            return models[name]()
        raise ValueError(f"{name} não prevê quantis (válidos: {list(models)})")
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

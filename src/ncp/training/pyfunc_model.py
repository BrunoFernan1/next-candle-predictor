"""Modelo MLflow único: recebe features e devolve P(alta) para cada horizonte.

É o que o app ao vivo carrega via models:/<nome>@champion.
"""
import mlflow
import numpy as np
import pandas as pd


class DirectionModel(mlflow.pyfunc.PythonModel):
    sequence_length = 1   # linhas de features necessárias por previsão

    def __init__(self, models_by_horizon: dict, feature_columns: list[str], coverage_thresholds: dict):
        """coverage_thresholds: {horizonte: {cobertura: limiar de |p - 0.5|}} (medidos no walk-forward)."""
        self.models_by_horizon = models_by_horizon
        self.feature_columns = feature_columns
        self.coverage_thresholds = coverage_thresholds

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        X = model_input[self.feature_columns]
        return pd.DataFrame(
            {f"prob_up_{n}": np.asarray(m.predict_up(X), dtype=float) for n, m in self.models_by_horizon.items()},
            index=model_input.index,
        )


class SequenceDirectionModel(mlflow.pyfunc.PythonModel):
    """Rede recorrente (média de várias sementes). Recebe linhas CONSECUTIVAS de features em ordem
    temporal e devolve P(alta) por horizonte para cada linha com pelo menos L linhas antes de si."""

    def __init__(self, models: list, feature_columns: list[str], horizons: list[int], coverage_thresholds: dict):
        self.models = models
        self.feature_columns = feature_columns
        self.horizons = horizons
        self.coverage_thresholds = coverage_thresholds
        self.sequence_length = models[0].config.length

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        from ncp.training.dl_model import ensemble_proba

        X = model_input[self.feature_columns].to_numpy(np.float32)
        positions = np.arange(self.sequence_length - 1, len(X))
        if len(positions) == 0:
            raise ValueError(f"São necessárias pelo menos {self.sequence_length} linhas de features.")
        proba = ensemble_proba(self.models, X, positions)
        return pd.DataFrame({f"prob_up_{n}": proba[:, i] for i, n in enumerate(self.horizons)},
                            index=model_input.index[positions])

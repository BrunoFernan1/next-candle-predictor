"""Carrega o champion do MLflow e mantém uma cópia local para o app funcionar sem o MLflow.

- MLflow disponível: lê a versão do alias champion; se a cópia local for de outra versão,
  baixa a nova e apaga a antiga (só uma cópia em disco).
- MLflow indisponível: usa a cópia local e avisa.
"""
import json
import os
import shutil
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import mlflow
import pandas as pd
from mlflow import MlflowClient

from ncp.config import PROJECT_ROOT, get_settings

META_FILE = "meta.json"


@dataclass
class LiveModel:
    pyfunc: object
    version: str
    proven_edge: bool
    trained_until: str
    feature_columns: list[str]
    thresholds: dict[int, dict[float, float]]   # {horizonte: {cobertura: limiar de |p - 0.5|}}
    source: str                                  # "mlflow" | "cópia local"
    warnings: list[str] = field(default_factory=list)
    sequence_length: int = 1                     # linhas de features por previsão (rede = L; árvores = 1)
    recipe: str | None = None                    # ex.: "random_forest__sem_peso" ou "rede__lstm_L10_h64"
    reference: dict | None = None                # métricas fora da amostra da versão (holdout ou retreino)
    tags: dict = field(default_factory=dict)

    def predict_all(self, features: pd.DataFrame) -> pd.DataFrame:
        """prob_up_<n> para cada linha com histórico suficiente (índice = o das linhas de entrada)."""
        X = features[self.feature_columns]
        schema = getattr(getattr(self.pyfunc, "metadata", None), "get_input_schema", lambda: None)()
        if schema is not None:   # o MLflow exige os tipos exatos da assinatura (ex.: hour int32)
            X = X.astype({c.name: c.type.to_numpy() for c in schema.inputs if c.name in X.columns})
        return self.pyfunc.predict(X)

    def predict(self, features: pd.DataFrame) -> dict[int, float]:
        out = self.predict_all(features)
        return {int(c.rsplit("_", 1)[1]): float(out[c].iloc[-1]) for c in out.columns}

    def band(self, horizon: int, p: float) -> float | None:
        """Menor faixa de cobertura (mais confiante) em que a previsão entra; None = fora das faixas."""
        conf = abs(p - 0.5)
        hits = [b for b, thr in self.thresholds.get(horizon, {}).items() if conf >= thr]
        return min(hits) if hits else None


def cache_dir() -> Path:
    return PROJECT_ROOT / get_settings()["live"]["model_cache_dir"]


def mlflow_available(uri: str | None, timeout: float = 3) -> bool:
    if not uri:
        return False
    try:
        urllib.request.urlopen(f"{uri}/health", timeout=timeout)
        return True
    except Exception:
        return False


def _describe(client: MlflowClient, mv) -> dict:
    """Receita e métricas de referência (para a guia Desempenho). Falha aqui não impede o app de prever."""
    from ncp.training.registry import recipe_of, reference_of

    try:
        return {"recipe": recipe_of(client, mv), "reference": reference_of(client, mv)}
    except Exception as e:
        return {"recipe": None, "reference": None, "describe_error": str(e)}


def _download_champion(client: MlflowClient, name: str, alias: str, root: Path) -> dict:
    mv = client.get_model_version_by_alias(name, alias)
    version = str(mv.version)
    target = root / f"v{version}"
    if not (target / META_FILE).exists():
        tmp = root / f"_baixando_v{version}"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        mlflow.artifacts.download_artifacts(artifact_uri=f"models:/{name}/{version}", dst_path=str(tmp))
        meta = {"version": version, "tags": dict(mv.tags)} | _describe(client, mv)
        (tmp / META_FILE).write_text(json.dumps(meta, indent=2), encoding="utf-8")
        shutil.rmtree(target, ignore_errors=True)
        tmp.rename(target)
    else:   # com o MLflow ligado, renova tags (ex.: champion_desde), receita e referência da cópia local
        meta = json.loads((target / META_FILE).read_text(encoding="utf-8"))
        described = _describe(client, mv)
        meta |= {"tags": dict(mv.tags)} | (described if described.get("reference") else {})
        (target / META_FILE).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    for old in root.glob("v*"):   # só a cópia do champion atual fica em disco
        if old != target:
            shutil.rmtree(old, ignore_errors=True)
    return json.loads((target / META_FILE).read_text(encoding="utf-8")) | {"path": str(target)}


def _local_copy(root: Path) -> dict | None:
    copies = [p for p in root.glob("v*") if (p / META_FILE).exists()]
    if not copies:
        return None
    latest = max(copies, key=lambda p: int(p.name[1:]))
    return json.loads((latest / META_FILE).read_text(encoding="utf-8")) | {"path": str(latest)}


def load_champion() -> LiveModel:
    settings = get_settings()
    cfg = settings["mlflow"]
    root = cache_dir()
    root.mkdir(parents=True, exist_ok=True)
    warnings = []

    uri = os.environ.get("MLFLOW_TRACKING_URI")
    meta = None
    if mlflow_available(uri):
        mlflow.set_tracking_uri(uri)
        meta = _download_champion(MlflowClient(), cfg["registered_model_name"], cfg["champion_alias"], root)
        source = "mlflow"
    else:
        meta = _local_copy(root)
        source = "cópia local"
        warnings.append("MLflow indisponível: usando a cópia local do modelo.")
    if meta is None:
        raise RuntimeError("Nenhum modelo disponível: MLflow desligado e sem cópia local. "
                           "Rode scripts\\start_mlflow.bat e reinicie o app.")

    pyfunc = mlflow.pyfunc.load_model(meta["path"])
    inner = pyfunc.unwrap_python_model()
    proven = meta["tags"].get("vence_todas_linhas_de_base", "False") == "True"
    return LiveModel(
        pyfunc=pyfunc, version=meta["version"], proven_edge=proven,
        trained_until=meta["tags"].get("treinado_ate", "?"),
        feature_columns=list(inner.feature_columns),
        thresholds={int(n): {float(b): float(t) for b, t in d.items()} for n, d in inner.coverage_thresholds.items()},
        source=source, warnings=warnings, sequence_length=int(getattr(inner, "sequence_length", 1)),
        recipe=meta.get("recipe"), reference=meta.get("reference"), tags=meta["tags"],
    )


def direction(p: float) -> int:
    """1 = alta, -1 = baixa (mesma regra da avaliação: p > 0.5 é alta)."""
    return 1 if p > 0.5 else -1

"""Carrega o champion do MLflow e mantém uma cópia local para o app funcionar sem o MLflow.

- MLflow disponível: lê a versão do alias champion; se a cópia local for de outra versão,
  baixa a nova e apaga a antiga (só uma cópia em disco).
- MLflow indisponível: usa a cópia local e avisa.

Também carrega o champion do formato do candle (modelo registrado `live.candle_model`; o alvo vem do próprio
modelo), com cópia local própria em <model_cache_dir>/<nome do modelo>/. Sem ele, o app de direção continua
normalmente. Versões com aprovação parcial no holdout só expõem as saídas aprovadas (`approved_outputs`).

Os modelos abrem sem a checagem de dependências do MLflow (ver `requirement_warnings`) e com no máximo
`live.model_threads` threads por previsão (`limit_threads`), para o app não ocupar todos os núcleos da máquina.
"""
import importlib.metadata
import json
import os
import shutil
import socket
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from mlflow import MlflowClient

from ncp.config import PROJECT_ROOT, get_settings, instrument_path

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
    path: str | None = None                      # pasta da cópia local (cache das linhas de base do Desempenho)
    rule_probs: list[float] | None = None        # regra simples no lugar de um modelo treinado: tudo o que ela pode prever

    @property
    def simple_rule(self) -> bool:
        return self.rule_probs is not None

    @property
    def always(self) -> str | None:
        """"alta" ou "baixa" quando a regra simples só aponta para um lado (ex.: persistência do GOLD D1)."""
        if not self.rule_probs:
            return None
        return "alta" if min(self.rule_probs) > 0.5 else "baixa" if max(self.rule_probs) <= 0.5 else None

    def predict_all(self, features: pd.DataFrame) -> pd.DataFrame:
        """prob_up_<n> para cada linha com histórico suficiente (índice = o das linhas de entrada)."""
        return self.pyfunc.predict(typed_input(self.pyfunc, features[self.feature_columns]))

    def predict(self, features: pd.DataFrame) -> dict[int, float]:
        out = self.predict_all(features)
        return {int(c.rsplit("_", 1)[1]): float(out[c].iloc[-1]) for c in out.columns}

    def band(self, horizon: int, p: float) -> float | None:
        """Menor faixa de cobertura (mais confiante) em que a previsão entra; None = fora das faixas."""
        conf = abs(p - 0.5)
        hits = [b for b, thr in self.thresholds.get(horizon, {}).items() if conf >= thr]
        return min(hits) if hits else None


def rule_probs_of(inner) -> list[float] | None:
    """Probabilidades possíveis de uma regra simples (taxa constante, persistência), em todos os horizontes; None se algum
    horizonte usa um modelo treinado."""
    models = list(getattr(inner, "models_by_horizon", {}).values())
    if not models or not all(hasattr(m, "possible_probs") for m in models):
        return None
    return [p for m in models for p in m.possible_probs()]


def candle_edge(tags: dict) -> bool:
    """As faixas passaram no critério de aprovação do holdout: todas as saídas x todas as linhas de base ou, nas versões
    registradas com `criterio_aprovacao = media` (GOLD D1), a média das saídas."""
    if tags.get("criterio_aprovacao") == "media":
        return tags.get("vence_linhas_de_base_media") == "True"
    return tags.get("vence_todas_linhas_de_base", "False") == "True"


def typed_input(pyfunc, X: pd.DataFrame) -> pd.DataFrame:
    """O MLflow exige os tipos exatos da assinatura (ex.: hour int32)."""
    schema = getattr(getattr(pyfunc, "metadata", None), "get_input_schema", lambda: None)()
    if schema is not None:
        X = X.astype({c.name: c.type.to_numpy() for c in schema.inputs if c.name in X.columns})
    return X


@dataclass
class LiveCandleModel:
    """Champion do formato do candle: quantis (calibrados) de cada saída em % do fechamento do candle."""
    pyfunc: object
    version: str
    proven_edge: bool
    trained_until: str
    feature_columns: list[str]
    target: str                                  # alvo de [targets.<nome>]
    outputs: list[str]
    quantiles: list[float]
    source: str
    warnings: list[str] = field(default_factory=list)
    sequence_length: int = 1
    recipe: str | None = None
    reference: dict | None = None                # métricas fora da amostra da versão (holdout ou retreino)
    tags: dict = field(default_factory=dict)
    path: str | None = None

    @property
    def by_mean(self) -> bool:
        return self.tags.get("criterio_aprovacao") == "media"

    @property
    def approved_outputs(self) -> list[str]:
        """Saídas aprovadas no holdout (tag da versão; sem a tag = todas): as que venceram TODAS as linhas de base ou, com
        `criterio_aprovacao = media`, todas as do alvo."""
        tag = self.tags.get("saidas_aprovadas_holdout")
        return [o for o in tag.split(",") if o] if tag else list(self.outputs)

    @property
    def horizons(self) -> list[int]:
        return sorted({int(o.rpartition("_")[2]) for o in self.outputs})

    def predict_all(self, features: pd.DataFrame) -> pd.DataFrame:
        """Colunas <saída>_q<q> (% do fechamento) para cada linha (índice = o das linhas de entrada)."""
        return self.pyfunc.predict(typed_input(self.pyfunc, features[self.feature_columns]))

    def predict(self, features: pd.DataFrame) -> dict[str, list[float]]:
        """{saída: [quantis em % do fechamento]} da última linha."""
        from ncp.training.pyfunc_model import shape_column

        out = self.predict_all(features).iloc[-1]
        return {o: [float(out[shape_column(o, q)]) for q in self.quantiles] for o in self.outputs}


def requirement_warnings(model_dir) -> list[str]:
    """Pacotes do requirements.txt do modelo com versão diferente da instalada (aviso no app). Substitui a checagem do
    MLflow ao abrir o modelo, que varre os ~33 mil arquivos dos pacotes instalados (5 a 11 s no 1º modelo, medido em
    2026-12-11)."""
    try:
        lines = (Path(model_dir) / "requirements.txt").read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    diffs = []
    for line in lines:
        req = line.split("#")[0].split(";")[0].strip()
        if "==" not in req:
            continue
        name, _, wanted = req.partition("==")
        name, wanted = name.split("[")[0].strip(), wanted.strip()
        try:
            have = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            have = None
        if have != wanted:
            diffs.append(f"{name} {wanted} no treino x {have or 'não instalado'} aqui")
    return [f"Versões de pacotes diferentes das do treino: {'; '.join(diffs)}."] if diffs else []


def limit_threads(obj, n: int, _seen: set | None = None) -> int:
    """n_jobs = n em todo estimador (scikit-learn, LightGBM) dentro do modelo; devolve quantos mudaram. As previsões não
    mudam com o número de threads (só a velocidade)."""
    seen = set() if _seen is None else _seen
    if id(obj) in seen or obj is None or isinstance(obj, (str, bytes, int, float, bool, np.ndarray, pd.DataFrame,
                                                          pd.Series)):
        return 0
    seen.add(id(obj))
    get_params = getattr(obj, "get_params", None)
    if callable(get_params):
        try:
            if "n_jobs" in get_params(deep=False):
                obj.set_params(n_jobs=n)
                return 1                         # não desce nas árvores de um estimador já limitado
        except Exception:
            pass
    if isinstance(obj, dict):
        children = list(obj.values())
    elif isinstance(obj, (list, tuple)):
        children = list(obj)
    else:
        children = list(getattr(obj, "__dict__", {}).values())
    return sum(limit_threads(c, n, seen) for c in children)


def open_pyfunc(path: str):
    """pyfunc do MLflow sem a checagem de dependências (ver requirement_warnings) e com threads limitadas."""
    pyfunc = mlflow.pyfunc.load_model(path, suppress_warnings=True)
    limit_threads(pyfunc.unwrap_python_model(), int(get_settings()["live"].get("model_threads", 2)))
    return pyfunc


def cache_dir() -> Path:
    return instrument_path(PROJECT_ROOT / get_settings()["live"]["model_cache_dir"])


def mlflow_available(uri: str | None, timeout: float = 0.5) -> bool:
    """O servidor do MLflow responde? Primeiro uma conexão com limite de `timeout` s: no Windows, cada conexão recusada
    leva ~2 s (medido em 2026-12-11: `localhost` 4,1 s, porque tenta o IPv6 antes; 127.0.0.1 2,0 s; com o limite,
    0,5 s). Só com a porta aberta confere o /health."""
    if not uri:
        return False
    try:
        parts = urllib.parse.urlsplit(uri)
        port = parts.port or (443 if parts.scheme == "https" else 80)
        socket.create_connection((parts.hostname, port), timeout=timeout).close()
        urllib.request.urlopen(f"{uri}/health", timeout=3)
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


def _describe_candle(client: MlflowClient, mv) -> dict:
    """Receita e referência (holdout ou retreino) de uma versão do formato do candle."""
    from ncp.training.registry import candle_reference

    try:
        return {"recipe": mv.tags.get("receita"), "reference": candle_reference(client, mv)}
    except Exception as e:
        return {"recipe": mv.tags.get("receita"), "reference": None, "describe_error": str(e)}


def _download_champion(client: MlflowClient, name: str, alias: str, root: Path, describe=None) -> dict:
    mv = client.get_model_version_by_alias(name, alias)
    version = str(mv.version)
    target = root / f"v{version}"
    if not (target / META_FILE).exists():
        tmp = root / f"_baixando_v{version}"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        mlflow.artifacts.download_artifacts(artifact_uri=f"models:/{name}/{version}", dst_path=str(tmp))
        meta = {"version": version, "tags": dict(mv.tags)} | (describe or _describe)(client, mv)
        (tmp / META_FILE).write_text(json.dumps(meta, indent=2), encoding="utf-8")
        shutil.rmtree(target, ignore_errors=True)
        tmp.rename(target)
    else:   # com o MLflow ligado, renova tags (ex.: champion_desde), receita e referência da cópia local
        meta = json.loads((target / META_FILE).read_text(encoding="utf-8"))
        described = (describe or _describe)(client, mv)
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


def load_champion(online: bool | None = None) -> LiveModel:
    """`online`: resultado de mlflow_available já checado (o app checa uma vez por início); None = checa aqui."""
    settings = get_settings()
    cfg = settings["mlflow"]
    root = cache_dir()
    root.mkdir(parents=True, exist_ok=True)
    warnings = []

    uri = os.environ.get("MLFLOW_TRACKING_URI")
    meta = None
    if mlflow_available(uri) if online is None else online:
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

    pyfunc = open_pyfunc(meta["path"])
    inner = pyfunc.unwrap_python_model()
    warnings += requirement_warnings(meta["path"])
    proven = meta["tags"].get("vence_todas_linhas_de_base", "False") == "True"
    return LiveModel(
        pyfunc=pyfunc, version=meta["version"], proven_edge=proven,
        trained_until=meta["tags"].get("treinado_ate", "?"),
        feature_columns=list(inner.feature_columns),
        thresholds={int(n): {float(b): float(t) for b, t in d.items()} for n, d in inner.coverage_thresholds.items()},
        source=source, warnings=warnings, sequence_length=int(getattr(inner, "sequence_length", 1)),
        recipe=meta.get("recipe"), reference=meta.get("reference"), tags=meta["tags"], path=meta["path"],
        rule_probs=rule_probs_of(inner),
    )


def load_candle_model(online: bool | None = None) -> tuple[LiveCandleModel | None, str | None]:
    """(modelo, motivo de não ter). Nunca levanta exceção: sem ele, o app de direção segue normalmente.
    `online`: como em load_champion."""
    settings = get_settings()
    name = settings["live"].get("candle_model")
    if not name:
        return None, "Nenhum modelo de formato do candle configurado (live.candle_model)."
    try:
        root = cache_dir() / name
        root.mkdir(parents=True, exist_ok=True)
        warnings = []
        uri = os.environ.get("MLFLOW_TRACKING_URI")
        if mlflow_available(uri) if online is None else online:
            mlflow.set_tracking_uri(uri)
            client = MlflowClient()
            if settings["mlflow"]["champion_alias"] not in client.get_registered_model(name).aliases:
                return None, f"{name} ainda não tem champion (promova com promote_model.bat <versão> --alvo <alvo>)."
            meta = _download_champion(client, name, settings["mlflow"]["champion_alias"], root, _describe_candle)
            source = "mlflow"
        else:
            meta, source = _local_copy(root), "cópia local"
            warnings.append("MLflow indisponível: usando a cópia local do modelo do formato do candle.")
        if meta is None:
            return None, f"Sem cópia local de {name}: ligue o MLflow e reinicie o app."
        pyfunc = open_pyfunc(meta["path"])
        inner = pyfunc.unwrap_python_model()
        warnings += requirement_warnings(meta["path"])
        return LiveCandleModel(
            pyfunc=pyfunc, version=meta["version"],
            proven_edge=candle_edge(meta["tags"]),
            trained_until=meta["tags"].get("treinado_ate", "?"), feature_columns=list(inner.feature_columns),
            target=inner.target_name, outputs=list(inner.models_by_output), quantiles=list(inner.quantiles),
            source=source, warnings=warnings, recipe=meta.get("recipe"), reference=meta.get("reference"),
            tags=meta["tags"], path=meta["path"]), None
    except Exception as e:
        return None, f"Modelo do formato do candle indisponível: {e}"


def direction(p: float) -> int:
    """1 = alta, -1 = baixa (mesma regra da avaliação: p > 0.5 é alta)."""
    return 1 if p > 0.5 else -1

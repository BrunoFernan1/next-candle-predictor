"""Configuração: config/settings.toml + .env, por instrumento (ativo + tempo gráfico).

As seções do arquivo são as do instrumento padrão (`[instruments] default`, o Ger40 H1). Cada outro instrumento
tem `[instruments.<nome>]` com as seções que mudam (ex.: `market`, `validation`, `mlflow`): elas são mescladas por
cima das do padrão, exceto `targets`, que é só do instrumento. O instrumento atual vem de `use_instrument` (app ao
vivo: um por laço/requisição), da variável de ambiente NCP_INSTRUMENTO (scripts: opção --instrumento) ou é o padrão.
"""
import os
import tomllib
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SETTINGS_PATH = PROJECT_ROOT / "config" / "settings.toml"
INSTRUMENT_ENV = "NCP_INSTRUMENTO"
REPLACED_SECTIONS = ("targets",)        # do próprio instrumento (os alvos e modelos registrados de um não valem no outro)
# nomes que precisam ser só do instrumento (senão um instrumento usaria os experimentos e modelos do outro)
OWN_NAMES = (("mlflow", "experiment_name"), ("mlflow", "registered_model_name"), ("lab", "experiment_name"),
             ("retrain", "experiment_name"), ("dl", "experiment_name"))
SHARED_SECTIONS = ("storage", "instruments")  # um banco só; tabelas já levam símbolo e tempo gráfico no nome
GLOBAL_KEYS = (("live", "port"), ("live", "poll_seconds"), ("features", "cross_assets"))   # um app só; grupos fixos

_current: ContextVar[str | None] = ContextVar("ncp_instrumento", default=None)


@lru_cache
def _file_settings() -> dict:
    load_dotenv(PROJECT_ROOT / ".env")
    with open(SETTINGS_PATH, "rb") as f:
        return tomllib.load(f)


def default_instrument() -> str:
    return _file_settings()["instruments"]["default"]


def instruments() -> list[str]:
    """Instrumentos configurados (o padrão primeiro)."""
    others = [k for k, v in _file_settings()["instruments"].items() if isinstance(v, dict)]
    return [default_instrument()] + [k for k in others if k != default_instrument()]


def current_instrument() -> str:
    return _current.get() or os.environ.get(INSTRUMENT_ENV) or default_instrument()


def _merge(base: dict, override: dict) -> dict:
    out = deepcopy(base)
    for k, v in override.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else deepcopy(v)
    return out


@lru_cache
def instrument_settings(name: str) -> dict:
    raw = _file_settings()
    if name not in instruments():
        raise ValueError(f"Instrumento desconhecido: {name} (configurados: {instruments()})")
    base = {k: v for k, v in raw.items() if k != "instruments"}
    if name == default_instrument():
        return base
    override = raw["instruments"][name]
    for section, key in [(s, None) for s in SHARED_SECTIONS] + list(GLOBAL_KEYS):
        if section in override and (key is None or key in override[section]):
            raise ValueError(f"[instruments.{name}] não pode mudar {section}{'.' + key if key else ''} (vale para todos).")
    out = _merge({k: v for k, v in base.items() if k not in REPLACED_SECTIONS}, override)
    out.setdefault("targets", {})
    for section, key in OWN_NAMES:
        if section in base and out[section][key] == base[section][key]:
            raise ValueError(f"[instruments.{name}] precisa de {section}.{key} próprio (o do padrão é {base[section][key]}).")
    return out


def get_settings() -> dict:
    """Configuração do instrumento atual (não alterar o dicionário devolvido: é compartilhado)."""
    return instrument_settings(current_instrument())


@contextmanager
def use_instrument(name: str):
    """Dentro do bloco, get_settings() é a do instrumento `name` (só nesta thread/tarefa)."""
    instrument_settings(name)
    token = _current.set(name)
    try:
        yield
    finally:
        _current.reset(token)


def set_instrument(name: str | None) -> str:
    """Escolhe o instrumento do processo (scripts; vale também para processos filhos)."""
    if name:
        instrument_settings(name)
        os.environ[INSTRUMENT_ENV] = name
    return current_instrument()


def add_instrument_argument(parser) -> None:
    parser.add_argument("--instrumento", default=None,
                        help=f"ativo e tempo gráfico de [instruments] (padrão: {default_instrument()}; "
                             f"configurados: {', '.join(instruments())})")


def instrument_path(default_path: Path) -> Path:
    """Pasta de dados do instrumento atual: a do padrão fica onde está; a dos outros, em data/instrumentos/<nome>/."""
    name = current_instrument()
    if name == default_instrument():
        return default_path
    return PROJECT_ROOT / "data" / "instrumentos" / name / default_path.relative_to(PROJECT_ROOT / "data")


def sqlite_url() -> str:
    path = PROJECT_ROOT / get_settings()["storage"]["sqlite_path"]
    return f"sqlite:///{path.as_posix()}"

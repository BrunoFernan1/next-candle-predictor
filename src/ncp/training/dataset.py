"""Dataset de treino: features + targets + colunas de avaliação (preço futuro e custo)."""
import numpy as np
import pandas as pd

from ncp.config import get_settings
from ncp.data import bronze
from ncp.features.build import asset_symbols, build_dataset, feature_columns, needs_m30
from ncp.features.target import TargetSpec, default_target, future_close, target_column


def future_close_column(n: int) -> str:
    return f"future_close_{n}"


def load_training_data(bronze_df: pd.DataFrame | None = None, groups=(),
                       m30: pd.DataFrame | None = None, assets: dict[str, pd.DataFrame] | None = None,
                       target: TargetSpec | None = None) -> pd.DataFrame:
    """Linhas completas a partir de market.train_start, com close, custo e close futuro por horizonte.

    O close futuro só existe onde o target existe (mesma regra de validade do horizonte) e só nos alvos de direção.
    `groups`: grupos opcionais de features (ver ncp.features.build); a bronze M30 e as H1 dos outros
    ativos são lidas do banco quando necessárias. `target`: alvo (padrão: o do champion).
    """
    settings = get_settings()
    target = target or default_target()
    directional = target.horizons if target.kind != "quantis" else ()
    if bronze_df is None:
        bronze_df = bronze.read_bronze(bronze.get_engine(), bronze.default_table())
    if m30 is None and needs_m30(groups):
        m30 = bronze.read_bronze(bronze.get_engine(), bronze.bronze_table(settings["market"]["symbol"], "M30"))
    if assets is None and asset_symbols(groups):
        assets = {s: bronze.read_bronze(bronze.get_engine(), bronze.bronze_table(s, "H1")) for s in asset_symbols(groups)}
    bronze_df = bronze_df.sort_values("datetime").reset_index(drop=True)

    data = build_dataset(bronze_df, groups, m30, assets, target)
    prices = bronze_df[["datetime", "close", "spread"]].copy()
    for n in directional:
        prices[future_close_column(n)] = future_close(bronze_df, n)
    data = data.merge(prices, on="datetime", how="left")
    data["cost_points"] = data["spread"] * settings["market"]["point"]
    for n in directional:
        data.loc[data[target_column(n)].isna(), future_close_column(n)] = np.nan

    data = data[data["datetime"] >= settings["market"]["train_start"]]
    return data.reset_index(drop=True)


def purge_candles(target: TargetSpec | None = None) -> int:
    """Purga do walk-forward e do holdout: validation.purge_candles, ou o maior horizonte do alvo."""
    return max(get_settings()["validation"]["purge_candles"], (target or default_target()).max_horizon)


def split_holdout(data: pd.DataFrame, purge: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(desenvolvimento, holdout). Os últimos `purge` candles (padrão: validation.purge_candles) do
    desenvolvimento são removidos, porque seus targets olham para dentro do holdout."""
    cfg = get_settings()["validation"]
    purge = cfg["purge_candles"] if purge is None else purge
    is_holdout = data["datetime"] >= cfg["holdout_start"]
    dev = data[~is_holdout]
    dev = dev.iloc[: max(0, len(dev) - purge)]
    return dev.reset_index(drop=True), data[is_holdout].reset_index(drop=True)


def model_features(data: pd.DataFrame) -> list[str]:
    extra = {"close", "spread", "cost_points"}
    return [c for c in feature_columns(data) if c not in extra and not c.startswith("future_close_")]

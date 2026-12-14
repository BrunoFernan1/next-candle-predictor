"""Dataset de treino: features + targets + colunas de avaliação (preço futuro e custo)."""
import numpy as np
import pandas as pd

from ncp.config import get_settings
from ncp.data import bronze
from ncp.features.build import asset_symbols, build_dataset, feature_columns, needs_m30
from ncp.features.target import TargetSpec, default_target, future_close, target_column


def future_close_column(n: int) -> str:
    return f"future_close_{n}"


def swap_costs(bronze_df: pd.DataFrame, horizons, market: dict) -> pd.DataFrame:
    """Custo (em preço; negativo = recebe) das noites de uma compra e de uma venda, por horizonte: a operação abre no início
    do candle t+1 e fecha no fim do t+n, então passa pelas viradas de t+1 a t+n-1 (n=1: nenhuma). A virada de
    `swap_triple_weekday` conta 3 noites. O MT5 só informa o swap de hoje: ele é aplicado como % do preço de cada dia.
    Sem swap configurado: nenhuma coluna."""
    out = pd.DataFrame(index=bronze_df.index)
    if "swap_buy_points" not in market:
        return out
    nights = pd.Series(np.where(bronze_df["datetime"].dt.weekday == market["swap_triple_weekday"], 3.0, 1.0),
                       index=bronze_df.index)
    for n in horizons:
        held = sum((nights.shift(-k) for k in range(1, n)), start=pd.Series(0.0, index=bronze_df.index))
        for side in ("buy", "sell"):
            rate = -market[f"swap_{side}_points"] * market["point"] / market["swap_reference_price"]
            out[f"swap_{side}_{n}"] = held * rate * bronze_df["close"]
    return out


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
    if target.kind == "binario":
        prices = prices.join(swap_costs(bronze_df, [n for n in directional if isinstance(n, int)], settings["market"]))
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


def holdout_window(settings) -> tuple[pd.Timestamp, pd.Timestamp]:
    """[início, fim) do holdout: holdout_end é o último dia incluído."""
    v = settings["validation"]
    return pd.Timestamp(v["holdout_start"]), pd.Timestamp(v["holdout_end"]) + pd.Timedelta(days=1)


def until_holdout_end(data: pd.DataFrame, settings) -> pd.DataFrame:
    """Só os candles até validation.holdout_end (inclusive): os seguintes são da avaliação ao vivo. Usado pelos
    holdouts e pelos registros (desde 2026-12-10 também no holdout da direção e da rede; antes, iam até o fim da
    bronze)."""
    return data[data["datetime"] < holdout_window(settings)[1]].reset_index(drop=True)


def model_features(data: pd.DataFrame) -> list[str]:
    extra = {"close", "spread", "cost_points"}
    return [c for c in feature_columns(data) if c not in extra and not c.startswith(("future_close_", "swap_"))]

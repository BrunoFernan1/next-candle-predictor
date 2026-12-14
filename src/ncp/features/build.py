"""Função ÚNICA de features, usada pelo treino e pelo app ao vivo (evita training/serving skew).

Uso: python -m ncp.features.build  -> grava a tabela features_<símbolo>_<tf> para inspeção.

Requisito do modo ao vivo: o histórico passado precisa conter a sessão (dia) inteira do candle
alvo mais pelo menos max(janelas) candles antes dela; ver tests/test_features.py.

Grupos opcionais (`groups`), testados no laboratório (ncp.training.lab); o padrão é só o conjunto
base (as 50 features das Fases 2–6). Cada grupo tem um prefixo de coluna próprio. Colunas dos grupos
podem ficar vazias (ex.: SMA200 do W1 antes de 2020-12); `complete` olha só o conjunto base, então
todos os experimentos usam as mesmas linhas. Grupos de outros ativos (`eua`, `europa`, ...) vêm de
features.cross_assets e precisam das bronzes H1 desses ativos (`assets`).
"""
import argparse

import pandas as pd

from ncp.config import add_instrument_argument, get_settings, set_instrument
from ncp.data import bronze
from ncp.features.brooks import bar_features, micro_channel_features, pullback_features, swing_features
from ncp.features.candles import candle_features
from ncp.features.cross_assets import cross_asset_features
from ncp.features.daily import daily_features
from ncp.features.moving_averages import moving_average_features
from ncp.features.target import TargetSpec, default_target, target_column
from ncp.features.windows import window_features


CROSS_GROUPS = list(get_settings()["features"].get("cross_assets", {}))
GROUP_PREFIXES = {"medias": "ma_", "diario": "day_", "barras": "bar_", "swings": "swing_",
                  "micro_canais": "mc_", "pullbacks": "pb_"} | {g: f"xa_{g}_" for g in CROSS_GROUPS}


def group_features(df: pd.DataFrame, group: str, m30: pd.DataFrame | None,
                   assets: dict[str, pd.DataFrame] | None = None) -> pd.DataFrame:
    cfg = get_settings()["features"]
    if group in CROSS_GROUPS:
        return cross_asset_features(df, group, assets or {}, cfg["return_lags"])
    if group == "medias":
        ma = cfg["moving_averages"]
        return moving_average_features(df, m30, ma["ema"], ma["sma"], ma["timeframes"])
    if group == "diario":
        return daily_features(df)
    ema = cfg["moving_averages"]["ema"]
    if group == "barras":
        b = cfg["brooks"]
        return bar_features(df, cfg["reference_window"], ema, b["reversal_min_tail"], b["reversal_close_zone"])
    if group == "swings":
        return swing_features(df, cfg["reference_window"])
    if group == "micro_canais":
        return micro_channel_features(df)
    if group == "pullbacks":
        return pullback_features(df, ema)
    raise ValueError(f"Grupo de features desconhecido: {group} (válidos: {list(GROUP_PREFIXES)})")


def groups_of(columns) -> list[str]:
    """Grupos opcionais usados por uma lista de colunas (ex.: as features de um modelo)."""
    return [g for g, prefix in GROUP_PREFIXES.items() if any(c.startswith(prefix) for c in columns)]


def needs_m30(groups) -> bool:
    return "medias" in groups and "M30" in get_settings()["features"]["moving_averages"]["timeframes"]


def asset_symbols(groups) -> list[str]:
    """Outros ativos cujas bronzes H1 os grupos pedem."""
    cross = get_settings()["features"].get("cross_assets", {})
    return list(dict.fromkeys(s for g in groups if g in cross for s in cross[g]))


def build_features(bronze_df: pd.DataFrame, groups=(), m30: pd.DataFrame | None = None,
                   assets: dict[str, pd.DataFrame] | None = None) -> pd.DataFrame:
    """Retorna datetime + features. `complete` = todas as janelas do conjunto base preenchidas."""
    cfg = get_settings()["features"]
    df = bronze_df.sort_values("datetime").reset_index(drop=True)
    cf = candle_features(df)
    wf = window_features(df, cf, cfg["count_windows"], cfg["return_lags"], cfg["reference_window"])
    feats = pd.concat([df[["datetime"]], cf, wf], axis=1)
    feats = feats.drop(columns=cfg.get("exclude", []))        # colunas sem informação no tempo gráfico do instrumento
    complete = feats[feature_columns(feats)].notna().all(axis=1)
    feats = pd.concat([feats] + [group_features(df, g, m30, assets) for g in groups], axis=1)
    feats["complete"] = complete
    return feats


def feature_columns(feats: pd.DataFrame) -> list[str]:
    return [c for c in feats.columns if c not in ("datetime", "complete") and not c.startswith(("target_", "aux_"))]


def build_dataset(bronze_df: pd.DataFrame, groups=(), m30: pd.DataFrame | None = None,
                  assets: dict[str, pd.DataFrame] | None = None, target: TargetSpec | None = None) -> pd.DataFrame:
    """Features + alvos (padrão: o do champion, ver ncp.features.target), linhas completas apenas."""
    df = bronze_df.sort_values("datetime").reset_index(drop=True)
    data = pd.concat([build_features(df, groups, m30, assets), (target or default_target()).compute(df)], axis=1)
    return data[data["complete"]].reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Grava a tabela de features (inspeção) e conta os targets.")
    add_instrument_argument(parser)
    set_instrument(parser.parse_args().instrumento)
    settings = get_settings()
    symbol, tf = settings["market"]["symbol"], settings["market"]["timeframe"]
    engine = bronze.get_engine()
    data = build_dataset(bronze.read_bronze(engine, bronze.bronze_table(symbol, tf)))

    table = f"features_{symbol.lower()}_{tf.lower()}"
    out = data.drop(columns="complete")
    out["datetime"] = out["datetime"].dt.strftime("%Y-%m-%d %H:%M:%S")
    out.to_sql(table, engine, if_exists="replace", index=False)

    train = data[data["datetime"] >= settings["market"]["train_start"]]
    print(f"{table}: {len(data)} linhas completas ({data['datetime'].min()} -> {data['datetime'].max()}), "
          f"{len(feature_columns(data))} features")
    print(f"A partir de {settings['market']['train_start']}: {len(train)} linhas")
    for n in settings["target"]["horizons"]:
        col = target_column(n)
        valid = train[col].dropna()
        print(f"  {col}: {len(valid)} com target | {len(train) - len(valid)} sem target "
              f"| taxa de alta = {valid.mean():.4f}")


if __name__ == "__main__":
    main()

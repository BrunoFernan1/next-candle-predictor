"""Função ÚNICA de features, usada pelo treino e pelo app ao vivo (evita training/serving skew).

Uso: python -m ncp.features.build  -> grava a tabela features_<símbolo>_<tf> para inspeção.

Requisito do modo ao vivo: o histórico passado precisa conter a sessão (dia) inteira do candle
alvo mais pelo menos max(janelas) candles antes dela; ver tests/test_features.py.
"""
import pandas as pd

from ncp.config import get_settings
from ncp.data import bronze
from ncp.features.candles import candle_features
from ncp.features.target import build_targets, target_column
from ncp.features.windows import window_features


def build_features(bronze_df: pd.DataFrame) -> pd.DataFrame:
    """Retorna datetime + features. `complete` = todas as janelas preenchidas."""
    cfg = get_settings()["features"]
    df = bronze_df.sort_values("datetime").reset_index(drop=True)
    cf = candle_features(df)
    wf = window_features(df, cf, cfg["count_windows"], cfg["return_lags"], cfg["reference_window"])
    feats = pd.concat([df[["datetime"]], cf, wf], axis=1)
    feats["complete"] = feats[feature_columns(feats)].notna().all(axis=1)
    return feats


def feature_columns(feats: pd.DataFrame) -> list[str]:
    return [c for c in feats.columns if c not in ("datetime", "complete") and not c.startswith("target_")]


def build_dataset(bronze_df: pd.DataFrame) -> pd.DataFrame:
    """Features + targets de todos os horizontes da config (linhas completas apenas)."""
    horizons = get_settings()["target"]["horizons"]
    df = bronze_df.sort_values("datetime").reset_index(drop=True)
    data = pd.concat([build_features(df), build_targets(df, horizons)], axis=1)
    return data[data["complete"]].reset_index(drop=True)


def main() -> None:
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

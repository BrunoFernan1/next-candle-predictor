"""Calibração conformal dos quantis com janela móvel (aprovada em 2026-10-24; K = 6 e 12 meses em teste).

Para o mês de teste m, olha as previsões FORA DA AMOSTRA dos K meses anteriores (as do walk-forward;
ao vivo, as dos K meses mais recentes já resolvidos) e, para cada quantil q, acha o deslocamento c_q,
em unidades da largura da faixa prevista w (último quantil - primeiro), que faria a fração do alvo
abaixo de q̂ + c_q·w ser q nesses meses. A faixa calibrada é q̂ + c_q·w: proporcional à própria
largura, então acompanha a volatilidade. Os últimos `purge` candles antes de m ficam fora da janela
(o alvo deles ainda não tinha acontecido no início do mês).
"""
import numpy as np
import pandas as pd


def band_width(Q: np.ndarray) -> np.ndarray:
    return Q[:, -1] - Q[:, 0]


def conformal_shifts(y: np.ndarray, Q: np.ndarray, quantiles) -> np.ndarray:
    """c_q de cada quantil (linhas com faixa de largura zero ficam fora)."""
    w = band_width(Q)
    ok = w > 0
    scores = (np.asarray(y, dtype=float)[ok, None] - Q[ok]) / w[ok, None]
    return np.array([np.quantile(scores[:, i], q) for i, q in enumerate(quantiles)])


def apply_shifts(Q: np.ndarray, shifts: np.ndarray) -> np.ndarray:
    """Quantis calibrados, ordenados por linha (não se cruzam)."""
    return np.sort(Q + shifts[None, :] * band_width(Q)[:, None], axis=1)


def rolling_calibration(preds: pd.DataFrame, target, months: int, purge: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(previsões calibradas, deslocamentos por mês). `preds`: prediction_frame de um alvo com quantis,
    com meses consecutivos. Só entram os meses que têm os `months` meses anteriores de previsões; as
    linhas saem na ordem de `preds`."""
    cols = list(target.pred_columns)
    month = preds["datetime"].dt.to_period("M")
    available = set(month)
    parts, shifts = [], []
    for key in target.outputs:
        g = preds[preds["horizon"] == key].sort_values("datetime")
        gm = g["datetime"].dt.to_period("M")
        for m in sorted(available):
            window = [m - k for k in range(months, 0, -1)]
            if not set(window) <= available:
                continue
            cal = g[gm.isin(window)]
            cal = cal.iloc[: len(cal) - purge]
            c = conformal_shifts(cal["y"].to_numpy(), cal[cols].to_numpy(), target.quantiles)
            test = g[gm == m].copy()
            test[cols] = apply_shifts(test[cols].to_numpy(), c)
            parts.append(test)
            shifts.append({"mes": str(m), "saida": key, **{f"c_{col}": v for col, v in zip(cols, c)}})
    return pd.concat(parts).sort_index().reset_index(drop=True), pd.DataFrame(shifts)   # ordem original das linhas

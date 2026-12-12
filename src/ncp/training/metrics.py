"""Métricas de probabilidade (binária e por classes), de quantis (pinball), utilidade (cobertura x
breakeven) e significância."""
import numpy as np
import pandas as pd
from sklearn import metrics

EPS = 1e-12


def row_logloss(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def probability_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    return {
        "logloss": float(row_logloss(y, p).mean()),
        "auc": float(metrics.roc_auc_score(y, p)) if len(np.unique(y)) > 1 else float("nan"),
        "brier": float(metrics.brier_score_loss(y, p)),
    }


def hit_rate(y: np.ndarray, p: np.ndarray) -> float:
    """Fração de direções certas (p > 0,5 = alta). Só para leitura: a métrica de decisão continua sendo a log-loss."""
    y, p = np.asarray(y), np.asarray(p)
    return float(np.where(p > 0.5, y == 1, y == 0).mean())


def class_logloss(y: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Log-loss por linha com várias classes: -log(P da classe observada). P: uma coluna por classe."""
    P = np.clip(np.asarray(P, dtype=float), EPS, 1)
    return -np.log(P[np.arange(len(P)), np.asarray(y).astype(int)])


def class_metrics(y: np.ndarray, P: np.ndarray) -> dict:
    """Brier = soma dos quadrados nas classes (escala diferente do Brier binário)."""
    y, P = np.asarray(y).astype(int), np.asarray(P, dtype=float)
    onehot = np.eye(P.shape[1])[y]
    return {
        "logloss": float(class_logloss(y, P).mean()),
        "auc": float(metrics.roc_auc_score(y, P, multi_class="ovr")) if len(np.unique(y)) == P.shape[1]
        else float("nan"),
        "brier": float(((P - onehot) ** 2).sum(axis=1).mean()),
        "acerto": float((P.argmax(axis=1) == y).mean()),
    }


def pinball(y: np.ndarray, Q: np.ndarray, quantiles) -> np.ndarray:
    """Perda pinball por linha, média dos quantis. Q: uma coluna por quantil (mesma ordem de `quantiles`)."""
    diff = np.asarray(y, dtype=float)[:, None] - np.asarray(Q, dtype=float)
    q = np.asarray(quantiles, dtype=float)[None, :]
    return np.maximum(q * diff, (q - 1) * diff).mean(axis=1)


def quantile_metrics(y: np.ndarray, Q: np.ndarray, quantiles) -> dict:
    """Pinball + fração do alvo abaixo de cada quantil previsto (calibração: deve ficar perto de q) e
    dentro da faixa entre o primeiro e o último quantil (ideal = último q - primeiro q)."""
    y, Q = np.asarray(y, dtype=float), np.asarray(Q, dtype=float)
    out = {"pinball": float(pinball(y, Q, quantiles).mean())}
    for i, q in enumerate(quantiles):
        out[f"abaixo_q{q:g}"] = float((y <= Q[:, i]).mean())
    out["dentro_faixa"] = float(((y >= Q[:, 0]) & (y <= Q[:, -1])).mean())
    if 0.5 in quantiles:
        out["mae_mediana"] = float(np.abs(y - Q[:, list(quantiles).index(0.5)]).mean())
    return out


def calibration_table(y: np.ndarray, p: np.ndarray, bins: int) -> pd.DataFrame:
    """Faixas por quantil da probabilidade prevista: média prevista x frequência observada."""
    df = pd.DataFrame({"y": y, "p": p})
    df["faixa"] = pd.qcut(df["p"], q=bins, duplicates="drop")
    return (df.groupby("faixa", observed=True)
              .agg(p_media=("p", "mean"), alta_observada=("y", "mean"), n=("y", "size"))
              .reset_index(drop=True))


def coverage_report(y, p, close, future_close, cost_points, bands, blocks=None, resamples: int = 0) -> pd.DataFrame:
    """Para os `band` candles mais confiantes (|p - 0.5|): acerto, pontos líquidos e breakeven.

    Direção: compra se p > 0.5, venda se p < 0.5. Pontos brutos = movimento a favor;
    custo = spread histórico do candle t. Breakeven = (perda média + custo médio) /
    (ganho médio + perda média) — taxa de acerto que zera o resultado líquido.
    """
    conf = np.abs(np.asarray(p) - 0.5)
    thresholds = {band: float(np.quantile(conf, 1 - band)) for band in bands}
    return coverage_by_thresholds(y, p, close, future_close, cost_points, thresholds, blocks, resamples)


def coverage_by_thresholds(y, p, close, future_close, cost_points, thresholds: dict, blocks=None,
                           resamples: int = 0) -> pd.DataFrame:
    """Mesmo relatório de coverage_report, com limiares de |p - 0.5| FIXOS ({faixa: limiar}).

    Usado ao vivo: os limiares vêm do treino, então a cobertura realizada pode diferir da faixa.
    Com `blocks` (semanas), também o intervalo de 95% dos pontos líquidos por operação e `p_liquido` = fração das
    reamostragens em que eles NÃO são positivos (vazios com menos de 2 semanas com sinais).
    """
    y, p = np.asarray(y), np.asarray(p)
    conf = np.abs(p - 0.5)
    direction = np.where(p > 0.5, 1.0, -1.0)
    gross = direction * (np.asarray(future_close) - np.asarray(close))
    cost = np.asarray(cost_points)
    hit = np.where(direction > 0, y == 1, y == 0)

    rows = []
    for band, thr in thresholds.items():
        sel = conf >= thr
        g, c, h = gross[sel], cost[sel], hit[sel]
        wins, losses = g[g > 0], -g[g <= 0]
        avg_win = wins.mean() if len(wins) else 0.0
        avg_loss = losses.mean() if len(losses) else 0.0
        denom = avg_win + avg_loss
        rows.append({
            "cobertura": band,
            "n": int(sel.sum()),
            "cobertura_realizada": float(sel.mean()) if len(sel) else float("nan"),
            "p_minimo_alta": 0.5 + thr,
            "p_maximo_baixa": 0.5 - thr,
            "taxa_acerto": float(h.mean()) if len(h) else float("nan"),
            "breakeven": float((avg_loss + c.mean()) / denom) if denom > 0 else float("nan"),
            "pontos_liquidos_medio": float((g - c).mean()) if len(g) else float("nan"),
            "pontos_liquidos_total": float((g - c).sum()),
        })
        if blocks is not None:
            rows[-1] |= net_points_interval(g - c, np.asarray(blocks)[sel], resamples)
    return pd.DataFrame(rows)


def net_points_interval(net: np.ndarray, blocks: np.ndarray, resamples: int) -> dict:
    """Intervalo de 95% dos pontos líquidos por operação, reamostrando blocos (semanas)."""
    if len(np.unique(blocks)) < 2:
        return {"ic95_inf_liquido": float("nan"), "ic95_sup_liquido": float("nan"), "p_liquido": float("nan")}
    d = block_bootstrap_diff(-net, np.zeros(len(net)), blocks, resamples)   # perda = -ganho
    return {"ic95_inf_liquido": -d["ic95_sup"], "ic95_sup_liquido": -d["ic95_inf"], "p_liquido": d["p_valor"]}


def holm(p_values, alpha: float) -> list[bool]:
    """Correção de Holm (vários testes ao mesmo tempo): quais hipóteses são rejeitadas no nível `alpha`."""
    p = np.asarray(p_values, dtype=float)
    reject = [False] * len(p)
    for rank, i in enumerate(np.argsort(p)):
        if p[i] > alpha / (len(p) - rank):
            break
        reject[i] = True
    return reject


def block_bootstrap_diff(loss_a, loss_b, blocks, resamples: int, seed: int = 0) -> dict:
    """Diferença média de log-loss (A - B) com reamostragem de blocos (semanas).

    p_valor = fração das reamostragens em que A NÃO é melhor (diferença >= 0).
    """
    df = pd.DataFrame({"d": np.asarray(loss_a) - np.asarray(loss_b), "b": np.asarray(blocks)})
    per_block = df.groupby("b")["d"].agg(["sum", "size"])
    sums, sizes = per_block["sum"].to_numpy(), per_block["size"].to_numpy()
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(sums), size=(resamples, len(sums)))
    boot = sums[pick].sum(axis=1) / sizes[pick].sum(axis=1)
    return {
        "diff_media": float(df["d"].mean()),
        "ic95_inf": float(np.quantile(boot, 0.025)),
        "ic95_sup": float(np.quantile(boot, 0.975)),
        "p_valor": float((boot >= 0).mean()),
    }

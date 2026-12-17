"""Alvos (targets). O do champion é a família `direcao`: close[t+n] > close[t] (empate/queda = 0).

Fica vazio (NaN) quando t+n não existe ainda ou não pode ser comparado a t pela regra `target.horizon_rule` do
instrumento (vale para todas as famílias):
- `mesma_semana` (Ger40, Usa500 M30): t+n na mesma semana que t — o gap do fim de semana é outro fenômeno. A pausa
  noturna é mantida. A semana vai de domingo a sábado (2026-12-14): nas ~4 semanas por ano em que só os EUA já mudaram
  de horário o Usa500 reabre no domingo às 23h, e esse candle é da semana que começa (o Ger40 não tem candle no domingo).
- `consecutivos` (BTCUSD M5, aprovada em 2026-10-26): t+n exatamente n candles do tempo gráfico depois de t, sem
  pausa nem buraco no meio (o BTC negocia no fim de semana, mas para de sexta 23h a sábado 09h).
- `pregoes_seguidos` (GOLD D1, aprovada em 2026-12-13): t+n é o n-ésimo candle seguinte, mesmo depois do fim de semana
  ou de um feriado (no diário, descartar sexta -> segunda deixaria 80% / 60% / 40% dos candles em n = 1 / 2 / 3).

Famílias (Etapa 0 da mudança de alvo, aprovada em 2026-10-24). O alvo padrão `direcao` vem de
[target]; os outros, de [targets.<nome>] do settings.toml (scripts\\lab.bat --alvo <nome>):
- `direcao` (tipo binario): close[t+n] > close[t]; horizonte n (candles) ou "fim_dia" (último
  fechamento do mesmo dia; o último candle do dia e o último dia da série ficam sem alvo).
- `direcao_zona_morta` (tipo classes: 0 = baixa, 1 = neutro, 2 = alta): o movimento de t a t+n,
  em %, é neutro se |movimento| <= múltiplo do horizonte x amplitude média (% do fechamento) dos
  `reference_window` candles até t, inclusive (a referência só usa o passado).
- `formato_candle` (tipo quantis): componentes do candle t+n em % do close[t] — `maxima`
  (high - close[t]), `minima` (close[t] - low) e `amplitude` (high - low). As colunas `aux_*`
  (amplitude do candle t e média dos `reference_window` candles até t) servem às linhas de base
  ingênuas, nunca aos modelos. Linhas sem a média ficam sem alvo. Com `seasonal_days` (D), também
  `aux_amplitude_hora_pct_<n>`: média das amplitudes dos D candles anteriores no MESMO HORÁRIO (hora:minuto) do
  candle t+n (aprovada em 2026-10-24 por hora; hora:minuto desde 2026-10-26, para o M5: no H1 é a mesma coisa) —
  estão em dias anteriores, então só usam dados até t. A hora 1 só existe no inverno europeu: os D candles dela
  podem vir do inverno anterior. Com `mean_windows` (GOLD D1, aprovado em 2026-12-14), também
  `aux_amplitude_media_pct_<w>`: média das amplitudes dos w candles até t, lidas pelo modelo `media_3_prazos`.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ncp.config import get_settings
from ncp.data.quality import timeframe_hours

FAMILY_KIND = {"direcao": "binario", "direcao_zona_morta": "classes", "formato_candle": "quantis"}
CLASSES = ["baixa", "neutro", "alta"]
COMPONENTS = ["maxima", "minima", "amplitude"]
END_OF_DAY = "fim_dia"
AUX_LAST = "aux_amplitude_pct"
AUX_MEAN = "aux_amplitude_media_pct"
SAME_WEEK, CONSECUTIVE, SESSIONS = "mesma_semana", "consecutivos", "pregoes_seguidos"
HORIZON_RULES = (SAME_WEEK, CONSECUTIVE, SESSIONS)


def aux_hour_column(n: int) -> str:
    return f"aux_amplitude_hora_pct_{n}"


def aux_mean_column(window: int) -> str:
    return f"{AUX_MEAN}_{window}"


def target_column(n) -> str:
    return f"target_{n}"


def quantile_column(q: float) -> str:
    return f"q_{q:g}"


def output_label(key) -> str:
    """Rótulo de uma saída nas métricas: 1 -> "n1", "maxima_1" -> "maxima_n1", "fim_dia" -> "fim_dia"."""
    if isinstance(key, (int, np.integer)):
        return f"n{key}"
    head, _, n = str(key).rpartition("_")
    return f"{head}_n{n}" if head and n.isdigit() else str(key)


def horizon_rule() -> str:
    """Regra de validade de t+n do instrumento atual (target.horizon_rule; padrão `mesma_semana`)."""
    rule = get_settings()["target"].get("horizon_rule", SAME_WEEK)
    if rule not in HORIZON_RULES:
        raise ValueError(f"target.horizon_rule inválida: {rule} (válidas: {list(HORIZON_RULES)})")
    return rule


def comparable(df: pd.DataFrame, n: int) -> pd.Series:
    """True onde o candle t+n existe e pode ser alvo de t, pela regra do instrumento (ver docstring do módulo)."""
    dt, rule = df["datetime"], horizon_rule()
    if rule == SESSIONS:
        return dt.shift(-n).notna()
    if rule == CONSECUTIVE:
        step = pd.Timedelta(hours=timeframe_hours(get_settings()["market"]["timeframe"]))
        return (dt.shift(-n) - dt) == n * step
    week = dt.dt.to_period("W-SAT")
    return week.shift(-n) == week


def future_close(df: pd.DataFrame, horizon) -> pd.Series:
    """close[t+n] comparável a t (`comparable`), ou o último close do mesmo dia ("fim_dia"); NaN se não existir."""
    if horizon == END_OF_DAY:
        day = df["datetime"].dt.normalize()
        last = df.groupby(day)["close"].transform("last")
        has_after = (day.shift(-1) == day) & (day < day.max())     # o último dia pode estar incompleto
        return last.where(has_after)
    return df["close"].shift(-horizon).where(comparable(df, horizon))


def build_targets(df: pd.DataFrame, horizons) -> pd.DataFrame:
    """Família `direcao`. df: bronze ordenada por datetime (datetime, close)."""
    out = pd.DataFrame(index=df.index)
    for n in horizons:
        fut = future_close(df, n)
        out[target_column(n)] = np.where(fut.notna(), (fut > df["close"]).astype(float), np.nan)
    return out


def amplitude_reference(df: pd.DataFrame, window: int) -> tuple[pd.Series, pd.Series]:
    """(amplitude do candle t, média das amplitudes dos `window` candles até t), em % do fechamento."""
    amp = (df["high"] - df["low"]) / df["close"] * 100
    return amp, amp.rolling(window, min_periods=window).mean()


def seasonal_amplitude(df: pd.DataFrame, days: int) -> pd.Series:
    """Em cada candle: média das amplitudes (% do fechamento) dos `days` candles ANTERIORES do mesmo horário
    (hora:minuto; no H1, a mesma hora)."""
    amp = (df["high"] - df["low"]) / df["close"] * 100
    slot = df["datetime"].dt.hour * 60 + df["datetime"].dt.minute
    return amp.groupby(slot).transform(lambda s: s.shift(1).rolling(days, min_periods=days).mean())


def dead_zone_targets(df: pd.DataFrame, horizons, multiples, window: int) -> pd.DataFrame:
    """Família `direcao_zona_morta`: 0 = baixa, 1 = neutro, 2 = alta."""
    _, ref = amplitude_reference(df, window)
    out = pd.DataFrame(index=df.index)
    for n, k in zip(horizons, multiples):
        fut = future_close(df, n)
        move = (fut / df["close"] - 1) * 100
        y = np.select([move > k * ref, move < -k * ref], [2.0, 0.0], default=1.0)
        out[target_column(n)] = np.where(fut.notna() & ref.notna(), y, np.nan)
    return out


def candle_targets(df: pd.DataFrame, horizons, components, window: int, seasonal_days: int | None = None,
                   mean_windows=()) -> pd.DataFrame:
    """Família `formato_candle`: componentes do candle t+n em % do close[t] + referências `aux_*`."""
    amp, ref = amplitude_reference(df, window)
    seasonal = seasonal_amplitude(df, seasonal_days) if seasonal_days else None
    c = df["close"]
    out = pd.DataFrame(index=df.index)
    for n in horizons:
        high, low = df["high"].shift(-n), df["low"].shift(-n)
        values = {"maxima": (high - c) / c * 100, "minima": (c - low) / c * 100, "amplitude": (high - low) / c * 100}
        valid = comparable(df, n) & ref.notna()
        for comp in components:
            out[target_column(f"{comp}_{n}")] = values[comp].where(valid)
        if seasonal is not None:
            out[aux_hour_column(n)] = seasonal.shift(-n)
    out[AUX_LAST] = amp
    out[AUX_MEAN] = ref
    for w in mean_windows:
        out[aux_mean_column(w)] = amp.rolling(w, min_periods=w).mean()
    return out


@dataclass(frozen=True)
class TargetSpec:
    """Um alvo: família + horizontes + parâmetros da família (ver docstring do módulo)."""
    name: str
    family: str
    horizons: tuple
    multiples: tuple = ()                 # direcao_zona_morta: um múltiplo por horizonte
    components: tuple = ()                # formato_candle
    quantiles: tuple = ()                 # formato_candle, em ordem crescente
    reference_window: int | None = None   # direcao_zona_morta e formato_candle
    seasonal_days: int | None = None      # formato_candle: referência sazonal por hora (linha de base)
    mean_windows: tuple = ()              # formato_candle: prazos (candles) do modelo media_3_prazos (não muda o alvo)
    calibration_months: int | None = None  # formato_candle: calibração conformal da faixa (não muda o alvo)
    recipe: str | None = None             # receita do laboratório (padrão: lab.recipe)
    baseline_rivals: tuple | None = None  # linhas de base do laboratório (padrão: lab.baseline_rivals)

    def __post_init__(self):
        if self.family not in FAMILY_KIND:
            raise ValueError(f"Família de alvo desconhecida: {self.family} (válidas: {list(FAMILY_KIND)})")
        def valid(n):
            return isinstance(n, int) and n > 0 or self.family == "direcao" and n == END_OF_DAY
        if not self.horizons or not all(valid(n) for n in self.horizons):
            raise ValueError(f"{self.name}: horizontes inválidos {self.horizons}")
        if self.family != "direcao" and not self.reference_window:
            raise ValueError(f"{self.name}: a família {self.family} precisa de reference_window")
        if self.family == "direcao_zona_morta" and len(self.multiples) != len(self.horizons):
            raise ValueError(f"{self.name}: um múltiplo da zona morta por horizonte")
        if self.family == "formato_candle":
            if not self.components or set(self.components) - set(COMPONENTS):
                raise ValueError(f"{self.name}: componentes válidos = {COMPONENTS}")
            if not self.quantiles or list(self.quantiles) != sorted(set(self.quantiles)) or \
                    not all(0 < q < 1 for q in self.quantiles):
                raise ValueError(f"{self.name}: quantis em ordem crescente, entre 0 e 1")
            if not all(0 < w <= self.reference_window for w in self.mean_windows):
                raise ValueError(f"{self.name}: mean_windows entre 1 e reference_window (as linhas válidas não mudam)")
        elif self.seasonal_days or self.calibration_months or self.mean_windows:
            raise ValueError(f"{self.name}: seasonal_days, calibration_months e mean_windows só existem no formato_candle")

    @property
    def kind(self) -> str:
        return FAMILY_KIND[self.family]

    @property
    def outputs(self) -> list:
        """Saídas previstas (uma coluna target_<saída> cada): horizontes, ou componente_n no formato do candle."""
        if self.family == "formato_candle":
            return [f"{c}_{n}" for n in self.horizons for c in self.components]
        return list(self.horizons)

    def horizon_of(self, output):
        """Horizonte de uma saída: "maxima_1" -> 1; nas famílias de direção a saída já é o horizonte."""
        if self.family == "formato_candle":
            return int(str(output).rpartition("_")[2])
        return output

    @property
    def pred_columns(self) -> list[str]:
        if self.kind == "binario":
            return ["p"]
        if self.kind == "classes":
            return [f"p_{c}" for c in CLASSES]
        return [quantile_column(q) for q in self.quantiles]

    @property
    def loss_name(self) -> str:
        return "pinball" if self.kind == "quantis" else "logloss"

    @property
    def max_horizon(self) -> int:
        """Maior número de candles à frente. "fim_dia" não entra: não atravessa o início de um mês
        (os folds e o holdout começam à meia-noite)."""
        return max((n for n in self.horizons if n != END_OF_DAY), default=0)

    def cache_tag(self) -> str:
        """Parte da chave de cache que identifica o alvo ("" no alvo padrão: caches antigos valem)."""
        if self == default_target():
            return ""
        return (f"|{self.family}|{self.horizons}|{self.multiples}|{self.components}|{self.quantiles}"
                f"|{self.reference_window}|{self.seasonal_days}")

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        """df: bronze ordenada por datetime. Colunas target_<saída> (+ aux_* no formato do candle)."""
        if self.family == "direcao":
            return build_targets(df, self.horizons)
        if self.family == "direcao_zona_morta":
            return dead_zone_targets(df, self.horizons, self.multiples, self.reference_window)
        return candle_targets(df, self.horizons, self.components, self.reference_window, self.seasonal_days,
                              self.mean_windows)


def default_target() -> TargetSpec:
    """O alvo do champion: `direcao` com target.horizons."""
    return TargetSpec("direcao", "direcao", tuple(get_settings()["target"]["horizons"]))


def spec_from_config(name: str, cfg: dict) -> TargetSpec:
    def tup(key):
        return tuple(cfg.get(key, ()))
    return TargetSpec(name, cfg["family"], tuple(cfg["horizons"]), multiples=tup("dead_zone_multiples"),
                      components=tup("components"), quantiles=tup("quantiles"),
                      reference_window=cfg.get("reference_window"), seasonal_days=cfg.get("seasonal_window_days"),
                      mean_windows=tup("mean_windows"),
                      calibration_months=cfg.get("calibration_months"), recipe=cfg.get("recipe"),
                      baseline_rivals=tuple(cfg["baseline_rivals"]) if "baseline_rivals" in cfg else None)


def target_spec(name: str) -> TargetSpec:
    """`direcao` (padrão, de [target]) ou um alvo de [targets.<nome>]."""
    configured = get_settings().get("targets", {})
    if name == "direcao":
        return default_target()
    if name not in configured:
        raise ValueError(f"Alvo desconhecido: {name} (válidos: {['direcao'] + list(configured)})")
    return spec_from_config(name, configured[name])

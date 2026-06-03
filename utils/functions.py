import MetaTrader5 as mt5
import pandas as pd
from datetime import datetime


def get_current_wdo_contract(target_date: datetime, debug: bool = False) -> str:

    """
    Retorna o contrato WDO vigente na data target_date.
    Converte expiration_time (int) para datetime antes de comparar.
    """

    all_symbols = mt5.symbols_get()

    wdo_list = []
    for s in all_symbols:

        try:
            name = s.name
        except Exception:
            continue

        if not name.startswith("WDO"):
            continue

        expiry_raw = getattr(s, "expiration_time", None)

        # Converter expiry_raw (possivelmente int seconds) para datetime ou NaT
        if expiry_raw is None:
            expiry_dt = pd.NaT
        else:
            # expiry_raw pode ser 0 (alguns servidores). Tratar 0 como NaT.
            try:
                expiry_dt = pd.to_datetime(int(expiry_raw), unit="s", errors="coerce")
                # descartar timestamps absurdos (ex: 1970)
                if pd.notna(expiry_dt) and expiry_dt.year < 2000:
                    expiry_dt = pd.NaT
            except Exception:
                expiry_dt = pd.NaT

        wdo_list.append({"name": name, "expiry": expiry_dt})

    df_symbols = pd.DataFrame(wdo_list)
    if df_symbols.empty:
        raise ValueError("Nenhum símbolo WDO encontrado no MT5. Habilite WDO no Market Watch.")

    # Opcional: debug print
    if debug:
        print(">>> WDO symbols and expiries (raw):")
        print(df_symbols)

    # ordenar colocando NaT por último
    df_symbols = df_symbols.sort_values("expiry", na_position="last").reset_index(drop=True)

    target_ts = pd.Timestamp(target_date)

    # procurar contrato com expiry >= target_date
    candidates = df_symbols[df_symbols["expiry"].notna() & (df_symbols["expiry"] >= target_ts)]
    if not candidates.empty:
        return candidates.iloc[0]["name"]

    # se não encontrou, pegar o contrato com expiry mais próximo no futuro (ou último disponível)
    nonnull = df_symbols[df_symbols["expiry"].notna()]
    if not nonnull.empty:
        # tentar pegar o primeiro expiry após target_date (se houver)
        after = nonnull[nonnull["expiry"] >= target_ts]
        if not after.empty:
            return after.iloc[0]["name"]
        # senao pegar o contrato com maior expiry (último)
        return nonnull.iloc[-1]["name"]

    # último fallback: retorna o primeiro WDO encontrado (mesmo sem expiry)
    return df_symbols.iloc[0]["name"]


def fetch_contract_data(symbol: str, start: datetime, end: datetime) -> pd.DataFrame:

    if not mt5.symbol_select(symbol, True):
        raise RuntimeError(f"Falha ao selecionar símbolo {symbol} no Market Watch.")
    
    # força download do histórico
    mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_M5, 0, 1)

    rates = mt5.copy_rates_range(symbol, mt5.TIMEFRAME_M5, start, end)
    if rates is None or len(rates) == 0:
        print(f"⚠️ Nenhum dado retornado para {symbol} entre {start} e {end}")
        return pd.DataFrame()

    df = pd.DataFrame(rates)
    df["time"] = pd.to_datetime(df["time"], unit="s")
    df.rename(columns={"time": "datetime"}, inplace=True)
    df["symbol"] = symbol

    return df

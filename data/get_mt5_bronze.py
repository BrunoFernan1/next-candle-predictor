# %%
import argparse
from datetime import date, datetime, timedelta

import MetaTrader5 as mt5
import pandas as pd
import pandas_market_calendars as mcal

from sqlalchemy import exc
import sqlalchemy

from tqdm import tqdm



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


def date_range(start, end):
    start_date = datetime.strptime(start, '%Y-%m-%d')
    end_date = datetime.strptime(end, '%Y-%m-%d')
    delta = timedelta(days=1)
    
    dates = []
    while start_date <= end_date:
        dates.append(start_date.strftime('%Y-%m-%d'))
        start_date += delta
    return dates


# %%
yesterday = (date.today() - timedelta(days=1)).strftime('%Y-%m-%d')

parser = argparse.ArgumentParser()
parser.add_argument("--symbol", "-b", help="Símbolo do ticker", type=str)
parser.add_argument("--freq", "-f", help="Tempo gráfico", type=str)
parser.add_argument("--start", "-s", help='Data de início', default=yesterday, type=str)
parser.add_argument("--stop", "-p", help='Data de fim', default=yesterday, type=str)
args = parser.parse_args()

symbol = args.symbol
freq = args.freq
start = args.start
stop = args.stop
trading_days = date_range(start, stop)
table = f'{symbol}_{freq}_bronze'
TARGET_ENGINE = sqlalchemy.create_engine("sqlite:///./database/database.db")

# --- Inicializa MT5 ---
if not mt5.initialize():
    print("Falha ao inicializar MT5:", mt5.last_error())
    raise ValueError('⚠️ MT5 not started')

print("✅ MT5 started!")

# # --- Calendário da B3 (feriados) ---
# b3 = mcal.get_calendar("B3")
# schedule = b3.schedule(start_date=args.start, end_date=args.stop)
# trading_days = schedule.index.date  # array de dates

all_data = []
for day in tqdm(trading_days):
    try:
        # --- Coleta por dia ---
            date_str = datetime.strptime(day, "%Y-%m-%d").date()
            day_start = datetime.combine(date_str, datetime.min.time()).replace(hour=0, minute=0, second=0)
            day_end = datetime.combine(date_str, datetime.min.time()).replace(hour=23, minute=59, second=59)

            df_day = fetch_contract_data(symbol, day_start, day_end)
            
            if not df_day.empty:
                all_data.append(df_day)

                # Delete os dados com a data de referência para garantir integridade                
                with TARGET_ENGINE.connect() as con:
                    try:
                        state = f"DELETE FROM {table} WHERE DATE(datetime) = '{day}';"
                        con.execute(sqlalchemy.text(state))
                        con.commit()
                    except exc.OperationalError as e:
                        pass

    except:
        dias_semana = ("Segunda-feira", "Terça-feira", "Quarta-feira", "Quinta-feira", "Sexta-feira", "Sábado", "Domingo")
        date_ = datetime.strptime(day, '%Y-%m-%d')
        print('Erro ao inserir os dados do dia: ', day, dias_semana[date_.weekday()])
        continue

# --- Concatenação e detecção de gaps mais robusta ---
if all_data:
    df_all = pd.concat(all_data, ignore_index=True)
    df_all.sort_values("datetime", inplace=True)
    df_all.reset_index(drop=True, inplace=True)
    df_all['datetime_update'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

    # # Gera índice esperado apenas para os dias de pregão
    # expected_idx = pd.DatetimeIndex([])
    # for td in trading_days:
    #     s = pd.Timestamp(td).replace(hour=9, minute=0, second=0)
    #     e = pd.Timestamp(td).replace(hour=18, minute=25, second=0)
    #     expected_idx = expected_idx.union(pd.date_range(s, e, freq=freq))

    # present_idx = pd.DatetimeIndex(df_all["datetime"].unique())
    # missing = expected_idx.difference(present_idx)

    # if len(missing) > 0:
    #     print(f"\n🔎 Encontrados {len(missing)} candles faltando.")
    #     print("Gaps detectados:")
    #     for t in missing:
    #         print(t)
    #     print("\nDica: abra o gráfico correspondente no MT5 nas datas mostradas e role o histórico para trás para forçar download.")
    
    # else:
    #     print("\n✅ Nenhum gap encontrado. Série completa!")

    # Converte tipos uint64 para int64
    for col in df_all.select_dtypes(include='uint64').columns:
        df_all[col] = df_all[col].astype('int64')

    # Envia para o SQLite
    df_all.to_sql(table, TARGET_ENGINE, if_exists='append', index=False)
    print(f"\n✅ Série salva no banco de dados.")

else:
    print("⚠️ Nenhum dado coletado para o período.")

mt5.shutdown()

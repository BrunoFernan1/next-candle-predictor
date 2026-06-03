# %%
import argparse
import datetime

import pandas as pd

import sqlalchemy
from sqlalchemy import exc

from tqdm import tqdm


def import_query(path):
    with open(path, 'r') as open_file:
        return open_file.read()


def date_range(start, end):
    start_date = datetime.datetime.strptime(start, '%Y-%m-%d')
    end_date = datetime.datetime.strptime(end, '%Y-%m-%d')
    delta = datetime.timedelta(days=1)
    
    dates = []
    while start_date <= end_date:
        dates.append(start_date.strftime('%Y-%m-%d'))
        start_date += delta
    return dates


def ingest_date(query, table, symbol, freq, dt):

    # Substituição de '{date}' por uma data ex: 2024-05-06
    query_fmt = query.format(symbol=symbol, freq=freq, date=dt)

    # Executa a query e armazena o resultado em um DataFrame
    df = pd.read_sql(query_fmt, ORIGIN_ENGINE)

    # Delete os dados com a data de referência para garantir integridade
    with TARGET_ENGINE.connect() as con:
        try:
            state = f"DELETE FROM {table} WHERE dtRef = '{dt}';"
            con.execute(sqlalchemy.text(state))
            con.commit()
        except exc.OperationalError as e:
            pass
    
    # Enviando os dados para o banco de dados de destino
    df.to_sql(table, TARGET_ENGINE, if_exists='append', index=False)


# %%

now = datetime.datetime.now().strftime('%Y-%m-%d')

parser = argparse.ArgumentParser()
parser.add_argument("--feature_store", "-v", help="Nome da feature store", type=str)
parser.add_argument("--symbol", "-b", help="Símbolo do ticker", type=str)
parser.add_argument("--freq", "-f", help="Tempo gráfico", type=str)
parser.add_argument("--start", "-s", help='Data de início', default=now, type=str)
parser.add_argument("--stop", "-p", help='Data de fim', default=now, type=str)
args = parser.parse_args()

ORIGIN_ENGINE = sqlalchemy.create_engine("sqlite:///../../data/database/database.db")
TARGET_ENGINE = sqlalchemy.create_engine("sqlite:///../../data/database/database.db")

# Import da query
query = import_query(f'{args.feature_store}.sql')
dates = date_range(args.start, args.stop)
symbol = args.symbol
freq = args.freq
fs = args.feature_store
table = f'{symbol}_{freq}_{fs}'

for i in tqdm(dates):
    try:
        ingest_date(query, table, symbol, freq, i)

    except:
        dias_semana = ("Segunda-feira", "Terça-feira", "Quarta-feira", "Quinta-feira", "Sexta-feira", "Sábado", "Domingo")
        date = datetime.datetime.strptime(i, '%Y-%m-%d')
        print('Erro ao inserir os dados do dia: ', i, dias_semana[date.weekday()])
        continue

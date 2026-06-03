# %%
import argparse
from datetime import date, datetime, timedelta

import pandas as pd

import sqlalchemy
from sqlalchemy import exc

from tqdm import tqdm



def import_query(path):
    with open(path, 'r') as open_file:
        return open_file.read()


def date_range(start, end):
    start_date = datetime.strptime(start, '%Y-%m-%d')
    end_date = datetime.strptime(end, '%Y-%m-%d')
    delta = timedelta(days=1)
    
    dates = []
    while start_date <= end_date:
        dates.append(start_date.strftime('%Y-%m-%d'))
        start_date += delta
    return dates


def ingest_date(query, symbol, freq, dt):

    table = f'{symbol}_{freq}_silver'

    # Substituição de '{date}' por uma data ex: 2024-05-06
    query_fmt = query.format(symbol=symbol, freq=freq, date=dt)

    # Executa a query e armazena o resultado em um DataFrame
    df = pd.read_sql(query_fmt, ORIGIN_ENGINE)
    df['datetime_update'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

    # Delete os dados com a data de referência para garantir integridade
    with TARGET_ENGINE.connect() as con:
        try:
            state = f"DELETE FROM {table} WHERE DATE(datetime) = '{dt}';"
            con.execute(sqlalchemy.text(state))
            con.commit()
        except exc.OperationalError as e:
            pass
    
    # Enviando os dados para o banco de dados de destino
    df.to_sql(table, TARGET_ENGINE, if_exists='append', index=False)


# %%

yesterday = (date.today() - timedelta(days=1)).strftime('%Y-%m-%d')

parser = argparse.ArgumentParser()
parser.add_argument("--query_file_name", "-n", help="Nome do arquivo .sql", type=str)
parser.add_argument("--symbol", "-b", help="Símbolo do ticker", type=str)
parser.add_argument("--freq", "-f", help="Tempo gráfico", type=str)
parser.add_argument("--start", "-s", help='Data de início', default=yesterday, type=str)
parser.add_argument("--stop", "-p", help='Data de fim', default=yesterday, type=str)
args = parser.parse_args()

ORIGIN_ENGINE = sqlalchemy.create_engine("sqlite:///./database/database.db")
TARGET_ENGINE = sqlalchemy.create_engine("sqlite:///./database/database.db")

# Import da query
query = import_query(f'{args.query_file_name}.sql')
dates = date_range(args.start, args.stop)

for i in tqdm(dates):
    try:
        ingest_date(query, args.symbol, args.freq, i)

    except:
        dias_semana = ("Segunda-feira", "Terça-feira", "Quarta-feira", "Quinta-feira", "Sexta-feira", "Sábado", "Domingo")
        date_ = datetime.strptime(i, '%Y-%m-%d')
        print('Erro ao inserir os dados do dia: ', i, dias_semana[date_.weekday()])
        continue

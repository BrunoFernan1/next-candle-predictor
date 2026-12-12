"""Regra de "mês novo" do retreino mensal (scripts\\retrain.bat), sem dependências pesadas: o app também usa, para
avisar na guia Desempenho que já dá para retreinar."""
import pandas as pd


def last_complete_month(now: pd.Timestamp) -> pd.Period:
    return now.to_period("M") - 1


def has_new_month(trained_until: pd.Timestamp, now: pd.Timestamp) -> bool:
    """Existe um mês inteiro, já encerrado, depois do último candle de treino do champion?"""
    return last_complete_month(now).start_time > trained_until


def retrain_available_from(trained_until: pd.Timestamp) -> pd.Timestamp:
    """Primeiro dia em que `has_new_month` passa a valer: o dia seguinte ao fim do 1º mês inteiro depois do treino."""
    first = trained_until.to_period("M")
    if first.start_time <= trained_until:
        first += 1
    return (first + 1).start_time

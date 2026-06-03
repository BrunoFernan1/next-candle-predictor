# %%
# 1) Importação das bibliotecas
import os
import shutil

import pandas as pd
import numpy as np
import sqlalchemy

import mlflow # Usava antes a versão 2.22.1 com sklern 1.6.1

from sklearn import ensemble
from sklearn import metrics
from sklearn import model_selection
from sklearn import pipeline

from feature_engine import encoding

from imblearn.over_sampling import SMOTENC

import matplotlib.pyplot as plt
import scikitplot as skplt


def ks_statistic_from_roc(y_true, y_scores):
    fpr, tpr, thresholds = metrics.roc_curve(y_true, y_scores)
    return max(np.abs(tpr - fpr))

def salva_plot_temp(plot, nome_plot, pasta):
    plt.savefig(f'{pasta}/{nome_plot}')

def report_metrics(y_true, y_proba, cohort=0.5, name_report=None):

        y_pred = (y_proba[:,1]>cohort).astype(int)

        acc = metrics.accuracy_score(y_true, y_pred)
        auc = metrics.roc_auc_score(y_true, y_proba[:,1])
        precision = metrics.precision_score(y_true, y_pred)
        recall = metrics.recall_score(y_true, y_pred)
        f1 = metrics.f1_score(y_true, y_pred)
        ap = metrics.average_precision_score(y_true, y_proba[:,1])
        ks_statistic = ks_statistic_from_roc(y_true, y_proba[:,1])

        res = {
            f'{name_report} Acurácia': acc,
            f'{name_report} Curva ROC': auc,
            f'{name_report} Precisão': precision,
            f'{name_report} Recall': recall,
            f'{name_report} F1-Score': f1,
            f'{name_report} average_precision_score': ap,
            f'{name_report} ks_statistic': ks_statistic
        }

        return res

# %%
# SAMPLE
## 2)Conexão com o banco de dados e leitura da base de dados

engine = sqlalchemy.create_engine("sqlite:///../../data/database/database.db")
symbol = 'Ger40'
freq = '5min'
n_next_target = 1

with open('abt.sql', 'r') as open_file:
    query = open_file.read()

query_fmt = query.format(symbol=symbol, freq=freq, n_next_target=n_next_target)

df = pd.read_sql(query_fmt, engine)

df

# %%
## DATA PARTITION
## 3) Separação de bases entre treino, test e oot

df_oot = df[df['date'] == df['date'].max()]
df_train = df[df['date'] < df['date'].max()]

target = f'flHighCloseNext{n_next_target}'
features = df_train.columns[2:-1].to_list()
print(features)


# %%
## SAMPLING
X_train, X_test, y_train, y_test = model_selection.train_test_split(df_train[features],
                                                                    df_train[target],
                                                                    random_state=42,
                                                                    train_size=0.8,
                                                                    stratify=df_train[target])

print('Taxa de resposta na base de Train (%):', y_train.mean() * 100)
print('Taxa de resposta na base de Test (%):', y_test.mean() * 100)


# %%
## EXPLORE
## 4.1) Análise Descritiva das features

describe = X_train.describe()
na_values = X_train.isna().sum().sort_values()

df_eda = X_train.copy()
df_eda[target] = y_train.copy()
df_eda.groupby([target]).describe().T.head(100)


# %%
## MODIFY
## 4) Separação de features categóricas e numéricas

cat_features = X_train.dtypes[X_train.dtypes == 'object'].index.to_list()
num_features = list(set(features) - set(cat_features))
print(len(cat_features), 'Features categóricas:', cat_features)


# %%
# Aplicando resampling com SMOTENC
# smotenc = SMOTENC(cat_features, sampling_strategy=0.6, random_state = 42)
# X_train, y_train = smotenc.fit_resample(X_train, y_train)

# print('Taxa de resposta na base de Train Após Resampling (%):', y_train.mean() * 100)

# %%
# Configurações do MLflow
mlflow.set_tracking_uri(uri="http://192.168.200.170:8000")
mlflow.set_experiment(experiment_id=1)
mlflow.sklearn.autolog(
                       log_input_examples=True,
                       log_model_signatures=True,
                       log_models=False,
                       log_datasets=False
                       )

# %%
## MODEL
## 5) Criação dos transformadores, modelo e pipeline de treino

# Ajuste conforme o corte na probabilidade 
corte_probabilidade = 0.5

with mlflow.start_run(run_name=f'RFC Grid Search D7 | Cohort: {corte_probabilidade} | No Resampling | Target: {round(y_train.mean() * 100, 2)}% | Filtro de dias (01, 07, 14, 21, 30) | {X_train.shape[0]} rows'):


    onehot = encoding.OneHotEncoder(variables=cat_features,
                                    drop_last=True)

    model = ensemble.RandomForestClassifier(
                                            criterion = 'entropy',
                                            n_estimators = 200,
                                            max_depth = 10,
                                            min_samples_split = 2,
                                            min_samples_leaf = 10,
                                            random_state=42,
                                            n_jobs=-2
                                        )

    model_pipeline = pipeline.Pipeline([
        ('One Hot Encoder', onehot),
        ('Modelo', model)
    ])

    # Ajuste de modelo
    model_pipeline.fit(X_train, y_train)

    y_train_pred = model_pipeline.predict(X_train)
    y_test_pred = model_pipeline.predict(X_test)
    y_oot_pred = model_pipeline.predict(df_oot[features])

    y_train_proba = model_pipeline.predict_proba(X_train)
    y_test_proba = model_pipeline.predict_proba(X_test)
    y_oot_proba = model_pipeline.predict_proba(df_oot[features])

    y_train_pred = (y_train_proba[:,1]>corte_probabilidade).astype(int)
    y_test_pred = (y_test_proba[:,1]>corte_probabilidade).astype(int)
    y_oot_pred = (y_oot_proba[:,1]>corte_probabilidade).astype(int)

    ## ASSESS
    report = {}
    report.update(report_metrics(y_train, y_train_proba, cohort=corte_probabilidade, name_report='Train'))
    report.update(report_metrics(y_test, y_test_proba, cohort=corte_probabilidade, name_report='Test'))
    report.update(report_metrics(df_oot[target], y_oot_proba, cohort=corte_probabilidade, name_report='Oot'))

    # Exporta gráficos na pasta temporária para logar no MLflow posteriormente
    pasta_temp = './temp'
    try:
        os.makedirs(pasta_temp)

    except:
        shutil.rmtree(pasta_temp)
        os.makedirs(pasta_temp)

    salva_plot_temp(skplt.metrics.plot_roc(y_train, y_train_proba), 'roc_curve_train.png', pasta = pasta_temp)
    salva_plot_temp(skplt.metrics.plot_roc(y_test, y_test_proba), 'roc_curve_test.png', pasta = pasta_temp)
    salva_plot_temp(skplt.metrics.plot_roc(df_oot[target], y_oot_proba), 'roc_curve_oot.png', pasta = pasta_temp)

    salva_plot_temp(skplt.metrics.plot_ks_statistic(y_train, y_train_proba), 'ks_statistic_train.png', pasta = pasta_temp)
    salva_plot_temp(skplt.metrics.plot_ks_statistic(y_test, y_test_proba), 'ks_statistic_test.png', pasta = pasta_temp)
    salva_plot_temp(skplt.metrics.plot_ks_statistic(df_oot[target], y_oot_proba), 'ks_statistic_oot.png', pasta = pasta_temp)

    salva_plot_temp(skplt.metrics.plot_precision_recall(y_train, y_train_proba), 'precision_recall_train.png', pasta = pasta_temp)
    salva_plot_temp(skplt.metrics.plot_precision_recall(y_test, y_test_proba), 'precision_recall_test.png', pasta = pasta_temp)
    salva_plot_temp(skplt.metrics.plot_precision_recall(df_oot[target], y_oot_proba), 'precision_recall_oot.png', pasta = pasta_temp)

    salva_plot_temp(skplt.metrics.plot_lift_curve(y_train, y_train_proba), 'lift_curve_train.png', pasta = pasta_temp)
    salva_plot_temp(skplt.metrics.plot_lift_curve(y_test, y_test_proba), 'lift_curve_test.png', pasta = pasta_temp)
    salva_plot_temp(skplt.metrics.plot_lift_curve(df_oot[target], y_oot_proba), 'lift_curve_oot.png', pasta = pasta_temp)

    salva_plot_temp(skplt.metrics.plot_confusion_matrix(y_train, y_train_pred, normalize=True), 'confusion_matrix_normalized_train.png', pasta = pasta_temp)
    salva_plot_temp(skplt.metrics.plot_confusion_matrix(y_test, y_test_pred, normalize=True), 'confusion_matrix_normalized_test.png', pasta = pasta_temp)
    salva_plot_temp(skplt.metrics.plot_confusion_matrix(df_oot[target], y_oot_pred, normalize=True), 'confusion_matrix_normalized_oot.png', pasta = pasta_temp)

    salva_plot_temp(skplt.metrics.plot_confusion_matrix(y_train, y_train_pred, normalize=False), 'confusion_matrix_absolute_train.png', pasta = pasta_temp)
    salva_plot_temp(skplt.metrics.plot_confusion_matrix(y_test, y_test_pred, normalize=False), 'confusion_matrix_absolute_test.png', pasta = pasta_temp)
    salva_plot_temp(skplt.metrics.plot_confusion_matrix(df_oot[target], y_oot_pred, normalize=False), 'confusion_matrix_absolute_oot.png', pasta = pasta_temp)

    try:
        importancia = pd.DataFrame({'features': X_train.columns, 'importance_perc': model_pipeline['Modelo'].feature_importances_ * 100})
        importancia.sort_values(by='importance_perc', ascending=False).to_html(f'{pasta_temp}/feature_importances.html', index=False)

    except:
         pass
    
    # logging metrics and other artifacts to MLflow
    mlflow.log_metrics(report)
    mlflow.log_artifacts(pasta_temp)
    
    # remove pasta temporária
    shutil.rmtree(pasta_temp)


# %%
# Explicação do Lift Curve

# df_analise = pd.DataFrame({'target': y_test, 'proba': y_test_proba[:, 1]})
# df_analise.sort_values(by='proba', ascending=False, inplace=True)

# df_analise.head(1000)['target'].mean() / df_analise['target'].mean()


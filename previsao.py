# %%
import pandas as pd
import seaborn as sns
import matplotlib as mpl
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense


# %%
mpl.rcParams['figure.figsize'] = (10, 6)
mpl.rcParams['font.size'] = 18

df = pd.read_csv('./data/WDO_5m_SERIE_CONTINUA.csv', sep = ',')
df.drop_duplicates(inplace=True)
df.reset_index(drop=True, inplace=True)
df['datetime'] = pd.to_datetime(df['datetime'])
df.head()


# %%
df['timestamp'] = df['datetime'].astype('int64')
df = df[['timestamp', 'close']]

df.head()

# %%
# sns.lineplot(x = 'datetime', y = 'close', data = dados, label = 'dado_completo')

# %%
scaler = StandardScaler()

scaler.fit(df)
df_scaled = scaler.transform(df)
df_scaled


# %%
x = df_scaled[:, 0]
y = df_scaled[:, 1]

sns.lineplot(x = x, y = y, label = 'dado_escalado')
plt.ylabel('close')
plt.xlabel('timestamp')


# %%
tamanho_treino = int(len(df_scaled) * 0.9)
tamanho_teste = len(df_scaled) - tamanho_treino

x_treino = x[0:tamanho_treino]
y_treino = y[0:tamanho_treino]

x_teste = x[tamanho_treino:len(df_scaled)]
y_teste = y[tamanho_treino:len(df_scaled)]

sns.lineplot(x = x_treino, y = y_treino, label = 'treino')
sns.lineplot(x = x_teste, y = y_teste, label = 'teste')
plt.ylabel('close')
plt.xlabel('timestamp')


# %%
regressor = Sequential()
regressor.add(Dense(1, input_dim = 1, kernel_initializer = 'Ones', activation = 'linear', use_bias = False))
regressor.compile(loss = 'mean_squared_error', optimizer = 'adam')
regressor.summary()

# %%
regressor.fit(x_treino, y_treino)

y_predict = regressor.predict(x_treino)
sns.lineplot(x = x_treino, y = y_treino, label = 'treino')
sns.lineplot(x = x_treino, y = y_predict[:, 0], label = 'ajuste_treino')

# %%
d = {'timestamp': x_treino, 'close': y_predict[:, 0]}
resultados = pd.DataFrame(data = d)

resultados_transf = scaler.inverse_transform(resultados)
resultados_transf = pd.DataFrame(resultados_transf)
resultados_transf.columns = ['timestamp', 'close']

sns.lineplot(x = 'timestamp', y = 'close', data = df , label = 'treino')
sns.lineplot(x = 'timestamp', y = 'close', data = resultados_transf , label = 'ajuste_treino')

# %%
y_predict_teste = regressor.predict(x_teste)

d = {'timestamp': x_teste, 'close': y_predict_teste[:, 0]}
resultados_teste = pd.DataFrame(data = d)

resultados_transf_teste = scaler.inverse_transform(resultados_teste)
resultados_transf_teste = pd.DataFrame(resultados_transf_teste)
resultados_transf_teste.columns = ['timestamp', 'close']

sns.lineplot(x = 'timestamp', y = 'close', data = df , label = 'treino')
sns.lineplot(x = 'timestamp', y = 'close', data = resultados_transf , label = 'ajuste_treino')
sns.lineplot(x = 'timestamp', y = 'close', data = resultados_transf_teste , label = 'previsão')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
def TEST_EDA(name, path):
    df = pd.read_csv(path)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values('timestamp').set_index('timestamp')
    df = df.asfreq('h')
    df = df.interpolate()
    #Визуализация ряда
    plt.figure(figsize=(15, 5))
    plt.plot(df['value'])
    plt.title(name)
    plt.xlabel("time step")
    plt.ylabel("value")
    plt.show()
    #распределение
    sns.histplot(df['value'], bins = 50, kde = True)
    plt.title("Value Distribution: " + name)
    plt.xlabel('value')
    plt.ylabel('count')
    plt.show()
    #сезонные паттерны
    df['hour'] = df.index.hour
    sns.boxplot(x='hour', y='value', data=df)
    plt.title("Hourly Seasonality: " + name)
    plt.xlabel('hour')
    plt.ylabel('value')
    plt.show()

    #декомпозиция
    from statsmodels.tsa.seasonal import seasonal_decompose
    decomp = seasonal_decompose(df['value'], model='additive', period = 24)
    decomp.plot()
    plt.xlabel('time step')
    plt.show()
    #Rolling статистики
    rolling_mean = df['value'].rolling(24).mean()
    rolling_std = df['value'].rolling(24).std()

    plt.figure(figsize=(15, 5))
    plt.title('Rolling Statistics')
    plt.plot(df['value'], alpha=0.5)
    plt.plot(rolling_mean, label='Mean')
    plt.plot(rolling_std, label='Std')
    plt.xlabel('time step')
    plt.ylabel('value')
    plt.legend()
    plt.show()


    #Оценка нормального шума
    residual = decomp.resid.dropna()
    print("Residual mean: ", residual.mean(), "Residual std: ", residual.std())
    threshold = 3*residual.std()
    print('Threshold: ', threshold)
    #Feature engineering
    df['lag1'] = df['value'].shift(1)
    df['lag24'] = df['value'].shift(24)

    df['rolling_mean_24'] = df['value'].rolling(24).mean()
    df['rolling_std_24'] = df['value'].rolling(24).std()

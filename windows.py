import pandas as pd
import numpy as np
from srs.data import tr_files, ts_files
tr_files = sorted(tr_files)
ts_files = sorted(ts_files)
train_series = []
test_series = []
val_series = []

for file in tr_files:
    data = pd.read_csv(file)
    data=data['value'].values
    train_series.append(data)
train_series = np.concatenate(train_series)
mean = train_series.mean()
std = train_series.std()
train_series = (train_series - mean) / std


for file in ts_files:
    data = pd.read_csv(file)
    data=data['value'].values
    test_series.append(data)
test_series = np.concatenate(test_series)
test_series = (test_series - mean) / std



def create_windows(series, window_size, stride):
    windows = []
    for i in range(0, len(series) - window_size, stride):
        window = series[i:i + window_size]
        windows.append(window)
    return np.array(windows)

import tensorflow
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from srs.autoencoder import Conv1dAutoencoder, learning_rate, batch_size, num_epochs, criterion
from srs.windows import test_series, train_series, create_windows
from srs.data import ts_files
from srs.education import Education
from sklearn.metrics import precision_score, recall_score, f1_score
from torch.utils.data import TensorDataset, DataLoader



def Metrics(window_size, stride, test_series):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Conv1dAutoencoder(window_size).to(device)


    X_test = create_windows(test_series, window_size, stride)
    X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
    test_dataset = TensorDataset(X_test_tensor, X_test_tensor)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=True)

    model.eval()
    test_errors = []

    with torch.no_grad():
        for batch_X, _ in test_loader:
            batch_X = batch_X.to(device)
            reconstructed = model(batch_X)

            loss = torch.mean(torch.abs(batch_X - reconstructed), dim=1)
            test_errors.extend(loss.cpu().numpy())

    test_errors = np.array(test_errors)

    err = pd.Series(test_errors).rolling(window_size).mean()
    mean = err.rolling(stride).mean()
    std = err.rolling(stride).std()

    y_pred = (err > mean + 2 * std).fillna(0).astype(int)

    y = np.zeros(24192)
    anomalie = [(2881, 3168), (7021, 7140), (11053, 11172), (15085, 15204), (18134, 18144), (23041, 23318)]
    for start, end in anomalie:
        y[start: end] = 1
    y_windows = create_windows(y, window_size, stride)
    y_true = []
    for window in y_windows:
        y_true.append(int(window.max()))
    y_true = np.array(y_true)

    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    print(f"Window size: {window_size}")
    print(f"Precision: {precision:.3f}")
    print(f"Recall: {recall:.3f}")
    print(f"F1-score: {f1:.3f}")
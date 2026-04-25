import tensorflow
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from srs.autoencoder import Conv1dAutoencoder, learning_rate, batch_size, num_epochs, criterion
from srs.windows import train_series, create_windows, test_series
from srs.data import ts_files
from srs.education import Education
stride = 10
def Anomalie(window_size):
    print(f"window size: {window_size}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Conv1dAutoencoder(window_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    from torch.utils.data import DataLoader, TensorDataset

    X = create_windows(train_series, window_size, stride)
    split = int(len(X) * 0.8)
    X_train = X[:split]
    X_val = X[split:]

    X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
    train_dataset = TensorDataset(X_train_tensor, X_train_tensor)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
    val_dataset = TensorDataset(X_val_tensor, X_val_tensor)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=True)

    Education(train_loader, X_val_tensor, model, device, criterion, optimizer)

    # порог
    import numpy as np

    model.eval()
    errors = []

    with torch.no_grad():
        for batch_X, _ in train_loader:
            batch_X = batch_X.to(device)
            reconstructed = model(batch_X)

            loss = torch.mean(torch.abs(batch_X - reconstructed), dim=1)
            errors.extend(loss.cpu().numpy())

    errors = np.array(errors)

    err = pd.Series(errors).rolling(300).mean()

    mean = err.rolling(10).mean()
    std = err.rolling(10).std()

    for i in range(len(ts_files)):

        data = test_series[4032*i:4032*i+4032]
        X_test = create_windows(data, window_size, stride)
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

        err = pd.Series(errors).rolling(300).mean()
        preds = (err > mean + 2 * std).fillna(0).astype(int)

        import matplotlib.pyplot as plt

        anomaly_idx = np.where(preds == 1)[0]

        plt.figure(figsize=(18, 6))

        # временной ряд
        plt.plot(data, linewidth=1.2, label='Signal')

        # аномалии
        plt.scatter(
            anomaly_idx,
            data[anomaly_idx],
            color='red',
            s=35,
            label='Anomalies',
            zorder=3
        )

        plt.title("Anomaly Detection")
        plt.xlabel("Index")
        plt.ylabel("Value")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()

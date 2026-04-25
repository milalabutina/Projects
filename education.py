import tensorflow
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from srs.autoencoder import num_epochs
def Education(train_loader, X_val_tensor, model, device, criterion, optimizer):
    train_losses=[]
    val_losses=[]
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0

        for batch_x, _ in train_loader:
            batch_x = batch_x.to(device)

            output = model(batch_x)
            loss = criterion(output, batch_x)
            optimizer.zero_grad()

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        train_losses.append(avg_loss)
        with torch.no_grad():
            val_output = model(X_val_tensor)
            val_loss = criterion(val_output, X_val_tensor)
            val_losses.append(val_loss)

        print(f"Epoch [{epoch + 1}/{num_epochs}], Loss: {avg_loss:.6f}, Val: {val_loss:.6f}")
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Validation Loss")

    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.title("Training vs Validation Loss")

    plt.legend()
    plt.grid()

    plt.show()
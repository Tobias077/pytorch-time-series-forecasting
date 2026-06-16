import os

import matplotlib
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 42
SEQ_LEN = 24
BATCH_SIZE = 32
EPOCHS = 30
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGE_DIR = os.path.join(BASE_DIR, "images")


torch.manual_seed(SEED)
np.random.seed(SEED)


class TimeSeriesDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32).unsqueeze(-1)
        self.y = torch.tensor(y, dtype=torch.float32).unsqueeze(-1)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class LSTMForecaster(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=1, output_size=1):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        last_hidden = lstm_out[:, -1, :]
        output = self.fc(last_hidden)
        return output


class TransformerForecaster(nn.Module):
    def __init__(
        self,
        input_size=1,
        d_model=64,
        nhead=4,
        num_layers=2,
        dim_feedforward=128,
        output_size=1,
        seq_len=24,
    ):
        super().__init__()
        self.input_projection = nn.Linear(input_size, d_model)
        self.pos_embedding = nn.Parameter(torch.zeros(1, seq_len, d_model))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            batch_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
        )
        self.fc = nn.Linear(d_model, output_size)

    def forward(self, x):
        x = self.input_projection(x)
        x = x + self.pos_embedding
        transformer_out = self.transformer_encoder(x)
        last_hidden = transformer_out[:, -1, :]
        output = self.fc(last_hidden)
        return output


def generate_synthetic_series(n_points=2000):
    t = np.arange(n_points)
    series = (
        np.sin(0.02 * t)
        + 0.5 * np.sin(0.05 * t)
        + 0.001 * t
        + 0.2 * np.random.randn(n_points)
    )
    return series


def create_sliding_windows(series, seq_len):
    X = []
    y = []

    for i in range(len(series) - seq_len):
        X.append(series[i : i + seq_len])
        y.append(series[i + seq_len])

    return np.array(X), np.array(y)


def train_model(model, train_loader, epochs=30, lr=0.001):
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    train_losses = []

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0

        for batch_X, batch_y in train_loader:
            y_pred = model(batch_X)
            loss = loss_fn(y_pred, batch_y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(train_loader)
        train_losses.append(avg_loss)

        if (epoch + 1) % 5 == 0:
            print(f"Epoch [{epoch + 1}/{epochs}], Loss: {avg_loss:.6f}")

    return train_losses


def evaluate_model(model, test_loader, mean, std):
    model.eval()
    predictions = []

    with torch.no_grad():
        for batch_X, _ in test_loader:
            y_pred = model(batch_X)
            predictions.append(y_pred.numpy())

    predictions = np.concatenate(predictions).flatten()
    predictions_original = predictions * std + mean

    return predictions_original


def calculate_metrics(predictions, targets):
    mse = np.mean((predictions - targets) ** 2)
    mae = np.mean(np.abs(predictions - targets))
    return mse, mae


def save_synthetic_series_plot(series):
    plt.figure(figsize=(12, 4))
    plt.plot(series)
    plt.title("Synthetic Time-Series Data")
    plt.xlabel("Time Step")
    plt.ylabel("Value")
    plt.tight_layout()
    plt.savefig(os.path.join(IMAGE_DIR, "synthetic_time_series.png"), dpi=300)
    plt.close()


def save_loss_plot(losses, title, filename):
    plt.figure(figsize=(8, 4))
    plt.plot(losses)
    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.tight_layout()
    plt.savefig(os.path.join(IMAGE_DIR, filename), dpi=300)
    plt.close()


def save_comparison_plot(y_true, lstm_predictions, transformer_predictions):
    plt.figure(figsize=(12, 4))
    plt.plot(y_true[:200], label="Ground Truth")
    plt.plot(lstm_predictions[:200], label="LSTM Prediction")
    plt.plot(transformer_predictions[:200], label="Transformer Prediction")
    plt.title("LSTM vs Transformer for Time-Series Forecasting")
    plt.xlabel("Time Step")
    plt.ylabel("Value")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(IMAGE_DIR, "lstm_vs_transformer.png"), dpi=300)
    plt.close()


def main():
    os.makedirs(IMAGE_DIR, exist_ok=True)

    series = generate_synthetic_series()
    save_synthetic_series_plot(series)

    mean = series.mean()
    std = series.std()
    series_norm = (series - mean) / std

    X, y = create_sliding_windows(series_norm, SEQ_LEN)

    train_size = int(0.8 * len(X))
    X_train = X[:train_size]
    y_train = y[:train_size]
    X_test = X[train_size:]
    y_test = y[train_size:]

    train_dataset = TimeSeriesDataset(X_train, y_train)
    test_dataset = TimeSeriesDataset(X_test, y_test)

    generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
    )
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    y_test_original = y_test * std + mean

    print("Training LSTM model")
    lstm_model = LSTMForecaster()
    lstm_losses = train_model(lstm_model, train_loader, epochs=EPOCHS)
    save_loss_plot(lstm_losses, "LSTM Training Loss", "lstm_training_loss.png")
    lstm_predictions = evaluate_model(lstm_model, test_loader, mean, std)
    lstm_mse, lstm_mae = calculate_metrics(lstm_predictions, y_test_original)

    print("\nTraining Transformer Encoder model")
    transformer_model = TransformerForecaster(seq_len=SEQ_LEN)
    transformer_losses = train_model(transformer_model, train_loader, epochs=EPOCHS)
    save_loss_plot(
        transformer_losses,
        "Transformer Training Loss",
        "transformer_training_loss.png",
    )
    transformer_predictions = evaluate_model(transformer_model, test_loader, mean, std)
    transformer_mse, transformer_mae = calculate_metrics(
        transformer_predictions,
        y_test_original,
    )

    save_comparison_plot(y_test_original, lstm_predictions, transformer_predictions)

    print("\nModel Performance on Test Set")
    print("--------------------------------")
    print(f"LSTM                MSE: {lstm_mse:.6f}, MAE: {lstm_mae:.6f}")
    print(
        f"Transformer Encoder MSE: {transformer_mse:.6f}, "
        f"MAE: {transformer_mae:.6f}"
    )


if __name__ == "__main__":
    main()

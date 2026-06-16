# PyTorch Time-Series Forecasting

This project compares a simple LSTM model and a Transformer Encoder model for next-step forecasting on synthetic univariate time-series data. It is designed as a compact, beginner-friendly machine learning project that demonstrates a full PyTorch workflow from data generation to evaluation and visualization.

## Project Overview

The goal is to predict the next value in a sequence using the previous 24 time steps. The project uses a synthetic signal with trend, seasonality, and random noise, then trains two neural network architectures on sliding-window samples.

## Dataset

The dataset is generated synthetically with 2,000 time steps. It combines:

- a low-frequency sine wave
- a second sine wave with smaller amplitude
- a small upward linear trend
- Gaussian noise

The series is normalized before training so that both models learn on a stable input scale.

![Synthetic time series](images/synthetic_time_series.png)

## Model Architectures

**LSTM**

- One LSTM layer
- Hidden size of 64
- Final hidden state passed to a linear output layer
- Predicts one next-step value

**Transformer Encoder**

- Linear input projection from 1 feature to 64 dimensions
- Learnable positional embedding
- Two Transformer Encoder layers
- Four attention heads
- Final time-step representation passed to a linear output layer

## Training and Evaluation Workflow

1. Generate synthetic univariate time-series data.
2. Normalize the series using the mean and standard deviation.
3. Create sliding-window samples with a sequence length of 24.
4. Split the samples into 80% training data and 20% test data.
5. Train the LSTM model for 30 epochs.
6. Train the Transformer Encoder model for 30 epochs.
7. Evaluate both models on the test set using MSE and MAE.
8. Save training loss and prediction comparison figures.

## Results

| Model               |      MSE |      MAE |
| ------------------- | -------: | -------: |
| LSTM                | 0.051060 | 0.174867 |
| Transformer Encoder | 0.072732 | 0.213980 |

The LSTM model achieved lower prediction errors on this synthetic short univariate time-series dataset. The Transformer Encoder also captured the overall temporal trend, but produced smoother predictions and slightly underestimated peak values.

## Result Visualizations

### LSTM Training Loss

![LSTM training loss](images/lstm_training_loss.png)

### Transformer Training Loss

![Transformer training loss](images/transformer_training_loss.png)

### LSTM vs Transformer Predictions

![LSTM vs Transformer predictions](images/lstm_vs_transformer.png)

## How to Run the Project

Clone the repository and install the required packages:

```bash
pip install -r requirements.txt
```

Run the full training and evaluation pipeline:

```bash
python time_series_forecasting.py
```

The script saves all figures in the `images/` folder.

You can also open the notebook:

```bash
jupyter notebook time_series_forecasting.ipynb
```

## Technologies Used

- Python
- NumPy
- Matplotlib
- PyTorch
- Jupyter Notebook

## Key Learning Outcomes

- Creating synthetic sequential data for forecasting experiments
- Preparing normalized sliding-window samples for time-series modeling
- Building custom PyTorch `Dataset` and `DataLoader` objects
- Implementing and training LSTM and Transformer Encoder models
- Comparing models with regression metrics and visual diagnostics

## Possible Future Improvements

- Test the models on real-world time-series data
- Add validation data and early stopping
- Tune model hyperparameters such as hidden size, learning rate, and number of layers
- Compare against simple baselines such as persistence or moving average forecasts
- Extend the project to multi-step forecasting

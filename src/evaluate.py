import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error
from statsmodels.tsa.stattools import adfuller, acf, pacf
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
import pandas as pd
from model import LSTMModel, TimeSeriesPredictor
from data_loader import TimeSeriesDataLoader
import os

def statistical_analysis(data, title="Time Series"):
    """
    Perform statistical analysis on the time series data.

    Args:
        data (array-like): Time series data
        title (str): Title for plots
    """
    print(f"\n=== Statistical Analysis: {title} ===")

    # Basic statistics
    print(f"Mean: {np.mean(data):.2f}")
    print(f"Std: {np.std(data):.2f}")
    print(f"Min: {np.min(data):.2f}")
    print(f"Max: {np.max(data):.2f}")

    # Stationarity test (Augmented Dickey-Fuller)
    result = adfuller(data)
    print(f"ADF Statistic: {result[0]:.4f}")
    print(f"p-value: {result[1]:.4f}")
    print("Stationary" if result[1] < 0.05 else "Non-stationary")

    # Plot ACF and PACF
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    plot_acf(data, ax=ax1, lags=20)
    ax1.set_title(f'ACF - {title}')

    plot_pacf(data, ax=ax2, lags=20)
    ax2.set_title(f'PACF - {title}')

    plt.tight_layout()
    plt.savefig(f'plots/{title.lower().replace(" ", "_")}_acf_pacf.png')
    plt.show()

def evaluate_model(model, X_test, y_test, scaler, device='cpu'):
    """
    Evaluate the trained model.

    Args:
        model (nn.Module): Trained model
        X_test (torch.Tensor): Test input sequences
        y_test (torch.Tensor): Test target values
        scaler: Scaler used for data preprocessing
        device (str): Device to run evaluation on

    Returns:
        dict: Evaluation metrics
    """
    predictor = TimeSeriesPredictor(model, device)

    # Make predictions
    predictions = predictor.predict(X_test)

    # Inverse transform predictions and actual values
    pred_inv = scaler.inverse_transform(predictions.numpy())
    y_test_inv = scaler.inverse_transform(y_test.numpy())

    # Calculate metrics
    mse = mean_squared_error(y_test_inv, pred_inv)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test_inv, pred_inv)

    print("\n=== Model Evaluation ===")
    print(f"MSE: {mse:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"MAE: {mae:.4f}")

    return {
        'mse': mse,
        'rmse': rmse,
        'mae': mae,
        'predictions': pred_inv.flatten(),
        'actual': y_test_inv.flatten()
    }

def plot_predictions(actual, predictions, title="Predictions vs Actual"):
    """
    Plot predictions vs actual values.

    Args:
        actual (array-like): Actual values
        predictions (array-like): Predicted values
        title (str): Plot title
    """
    plt.figure(figsize=(12, 6))
    plt.plot(actual, label='Actual', color='blue')
    plt.plot(predictions, label='Predicted', color='red', linestyle='--')
    plt.title(title)
    plt.xlabel('Time Steps')
    plt.ylabel('Value')
    plt.legend()
    plt.grid(True)
    plt.savefig(f'plots/{title.lower().replace(" ", "_")}.png')
    plt.show()

def forecast_future(predictor, last_sequence, steps_ahead, scaler):
    """
    Forecast future values.

    Args:
        predictor (TimeSeriesPredictor): Trained predictor
        last_sequence (torch.Tensor): Last sequence from training data
        steps_ahead (int): Number of steps to forecast
        scaler: Scaler for inverse transformation

    Returns:
        array: Forecasted values
    """
    forecast = predictor.predict_sequence(last_sequence, steps_ahead)
    forecast = np.array(forecast).reshape(-1, 1)
    forecast_inv = scaler.inverse_transform(forecast)
    return forecast_inv.flatten()

def main():
    # Configuration
    data_path = "data/AirPassengers.csv"
    model_path = "models/lstm_model.pth"
    seq_length = 12
    steps_ahead = 12  # Forecast next 12 months

    if not os.path.exists(data_path):
        print(f"Data file {data_path} not found. Please download the Air Passengers dataset from Kaggle.")
        return

    if not os.path.exists(model_path):
        print(f"Model file {model_path} not found. Please train the model first.")
        return

    # Load data
    loader = TimeSeriesDataLoader(
        data_path=data_path,
        target_column="#Passengers",
        date_column="Month",
        seq_length=seq_length
    )

    df = loader.load_data()
    train_data, test_data = loader.preprocess_data()

    # Statistical analysis
    original_data = loader.inverse_transform(loader.scaled_data).flatten()
    statistical_analysis(original_data, "Original Data")

    # Load model
    model = LSTMModel(input_size=1, hidden_size=64, num_layers=2, output_size=1)
    model.load_state_dict(torch.load(model_path))
    model.eval()

    # Get test sequences
    X_test, y_test = loader.get_test_sequences()

    # Convert to tensors
    X_test = torch.FloatTensor(X_test)
    y_test = torch.FloatTensor(y_test)

    # Evaluate model
    results = evaluate_model(model, X_test, y_test, loader.scaler)

    # Plot predictions
    plot_predictions(results['actual'], results['predictions'], "Test Set Predictions")

    # Forecast future values
    predictor = TimeSeriesPredictor(model)
    last_sequence = torch.FloatTensor(loader.scaled_data[-seq_length:].flatten())

    forecast = forecast_future(predictor, last_sequence, steps_ahead, loader.scaler)

    print(f"\n=== Future Forecast ({steps_ahead} steps ahead) ===")
    for i, val in enumerate(forecast, 1):
        print(f"Step {i}: {val:.2f}")

    # Plot forecast
    plt.figure(figsize=(12, 6))
    plt.plot(original_data, label='Historical Data', color='blue')
    future_indices = range(len(original_data), len(original_data) + steps_ahead)
    plt.plot(future_indices, forecast, label='Forecast', color='red', linestyle='--')
    plt.title('Historical Data and Future Forecast')
    plt.xlabel('Time Steps')
    plt.ylabel('Passengers')
    plt.legend()
    plt.grid(True)
    plt.savefig('plots/forecast.png')
    plt.show()

if __name__ == "__main__":
    # Create plots directory if it doesn't exist
    os.makedirs('plots', exist_ok=True)
    main()

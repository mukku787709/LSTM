import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
import os

class TimeSeriesDataLoader:
    def __init__(self, data_path, target_column, date_column=None, test_size=0.2, seq_length=12):
        """
        Initialize the data loader.

        Args:
            data_path (str): Path to the CSV file
            target_column (str): Name of the target column
            date_column (str): Name of the date column (optional)
            test_size (float): Proportion of data for testing
            seq_length (int): Length of sequences for LSTM
        """
        self.data_path = data_path
        self.target_column = target_column
        self.date_column = date_column
        self.test_size = test_size
        self.seq_length = seq_length
        self.scaler = MinMaxScaler(feature_range=(0, 1))

    def load_data(self):
        """Load data from CSV file."""
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"Data file not found: {self.data_path}")

        df = pd.read_csv(self.data_path)

        if self.date_column:
            df[self.date_column] = pd.to_datetime(df[self.date_column])
            df = df.sort_values(self.date_column).set_index(self.date_column)

        self.data = df[self.target_column].values.reshape(-1, 1)
        return df

    def preprocess_data(self):
        """Preprocess the data: scaling and train/test split."""
        # Scale the data
        self.scaled_data = self.scaler.fit_transform(self.data)

        # Split into train and test
        train_size = int(len(self.scaled_data) * (1 - self.test_size))
        self.train_data = self.scaled_data[:train_size]
        self.test_data = self.scaled_data[train_size:]

        return self.train_data, self.test_data

    def create_sequences(self, data):
        """Create sequences for LSTM input."""
        X, y = [], []
        for i in range(len(data) - self.seq_length):
            X.append(data[i:(i + self.seq_length)])
            y.append(data[i + self.seq_length])
        return np.array(X), np.array(y)

    def get_train_sequences(self):
        """Get training sequences."""
        return self.create_sequences(self.train_data)

    def get_test_sequences(self):
        """Get test sequences."""
        return self.create_sequences(self.test_data)

    def inverse_transform(self, data):
        """Inverse transform scaled data."""
        return self.scaler.inverse_transform(data)

# Example usage
if __name__ == "__main__":
    # Assuming Air Passengers dataset
    loader = TimeSeriesDataLoader(
        data_path="data/AirPassengers.csv",
        target_column="#Passengers",
        date_column="Month"
    )

    df = loader.load_data()
    print("Data loaded successfully!")
    print(f"Data shape: {df.shape}")

    train_data, test_data = loader.preprocess_data()
    print(f"Train data shape: {train_data.shape}")
    print(f"Test data shape: {test_data.shape}")

    X_train, y_train = loader.get_train_sequences()
    X_test, y_test = loader.get_test_sequences()
    print(f"Train sequences: X={X_train.shape}, y={y_train.shape}")
    print(f"Test sequences: X={X_test.shape}, y={y_test.shape}")

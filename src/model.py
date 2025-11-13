import torch
import torch.nn as nn

class LSTMModel(nn.Module):
    def __init__(self, input_size=1, hidden_size=50, num_layers=2, output_size=1, dropout=0.2):
        """
        Initialize the LSTM model.

        Args:
            input_size (int): Number of input features
            hidden_size (int): Number of hidden units in LSTM
            num_layers (int): Number of LSTM layers
            output_size (int): Number of output features
            dropout (float): Dropout probability
        """
        super(LSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.lstm = nn.LSTM(input_size, hidden_size, num_layers,
                           batch_first=True, dropout=dropout if num_layers > 1 else 0)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        """
        Forward pass through the model.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, seq_length, input_size)

        Returns:
            torch.Tensor: Output tensor of shape (batch_size, output_size)
        """
        # Initialize hidden and cell states
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)

        # Forward propagate LSTM
        out, _ = self.lstm(x, (h0, c0))

        # Take the output of the last time step
        out = out[:, -1, :]

        # Apply dropout and fully connected layer
        out = self.dropout(out)
        out = self.fc(out)
        return out

class TimeSeriesPredictor:
    def __init__(self, model, device='cpu'):
        """
        Initialize the predictor.

        Args:
            model (nn.Module): Trained LSTM model
            device (str): Device to run the model on
        """
        self.model = model
        self.device = device
        self.model.to(device)
        self.model.eval()

    def predict(self, X):
        """
        Make predictions.

        Args:
            X (torch.Tensor): Input sequences

        Returns:
            torch.Tensor: Predictions
        """
        with torch.no_grad():
            X = X.to(self.device)
            predictions = self.model(X)
        return predictions.cpu()

    def predict_sequence(self, initial_sequence, steps_ahead):
        """
        Predict multiple steps ahead using the model recursively.

        Args:
            initial_sequence (torch.Tensor): Initial sequence to start prediction
            steps_ahead (int): Number of steps to predict ahead

        Returns:
            list: List of predicted values
        """
        predictions = []
        current_sequence = initial_sequence.clone()

        for _ in range(steps_ahead):
            pred = self.predict(current_sequence.unsqueeze(0))
            predictions.append(pred.item())

            # Update sequence: remove first element and append prediction
            current_sequence = torch.cat([current_sequence[1:], pred], dim=0)

        return predictions

# Example usage
if __name__ == "__main__":
    # Create model
    model = LSTMModel(input_size=1, hidden_size=64, num_layers=2, output_size=1)
    print(model)

    # Test with dummy data
    batch_size, seq_length = 32, 12
    X = torch.randn(batch_size, seq_length, 1)
    output = model(X)
    print(f"Input shape: {X.shape}")
    print(f"Output shape: {output.shape}")

    # Test predictor
    predictor = TimeSeriesPredictor(model)
    pred = predictor.predict(X[:1])
    print(f"Single prediction shape: {pred.shape}")

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from model import LSTMModel
from data_loader import TimeSeriesDataLoader
import os

def train_model(model, train_loader, criterion, optimizer, num_epochs, device):
    """
    Train the LSTM model.

    Args:
        model (nn.Module): The model to train
        train_loader (DataLoader): Training data loader
        criterion: Loss function
        optimizer: Optimizer
        num_epochs (int): Number of training epochs
        device: Device to train on

    Returns:
        list: Training losses
    """
    model.train()
    train_losses = []

    for epoch in range(num_epochs):
        epoch_loss = 0.0

        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)

            # Forward pass
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)

            # Backward pass and optimization
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        avg_epoch_loss = epoch_loss / len(train_loader)
        train_losses.append(avg_epoch_loss)

        if (epoch + 1) % 10 == 0:
            print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {avg_epoch_loss:.4f}')

    return train_losses

def validate_model(model, val_loader, criterion, device):
    """
    Validate the model.

    Args:
        model (nn.Module): The model to validate
        val_loader (DataLoader): Validation data loader
        criterion: Loss function
        device: Device to validate on

    Returns:
        float: Validation loss
    """
    model.eval()
    val_loss = 0.0

    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            val_loss += loss.item()

    return val_loss / len(val_loader)

def save_model(model, path):
    """Save the trained model."""
    torch.save(model.state_dict(), path)
    print(f"Model saved to {path}")

def load_model(model_class, path, **kwargs):
    """Load a saved model."""
    model = model_class(**kwargs)
    model.load_state_dict(torch.load(path))
    return model

def main():
    # Hyperparameters
    input_size = 1
    hidden_size = 64
    num_layers = 2
    output_size = 1
    seq_length = 12
    batch_size = 32
    num_epochs = 100
    learning_rate = 0.001
    test_size = 0.2

    # Device configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Data loading
    data_path = "data/AirPassengers.csv"
    if not os.path.exists(data_path):
        print(f"Data file {data_path} not found. Please download the Air Passengers dataset from Kaggle.")
        return

    loader = TimeSeriesDataLoader(
        data_path=data_path,
        target_column="#Passengers",
        date_column="Month",
        test_size=test_size,
        seq_length=seq_length
    )

    df = loader.load_data()
    train_data, test_data = loader.preprocess_data()

    X_train, y_train = loader.get_train_sequences()
    X_test, y_test = loader.get_test_sequences()

    # Create data loaders
    train_dataset = TensorDataset(torch.FloatTensor(X_train), torch.FloatTensor(y_train))
    test_dataset = TensorDataset(torch.FloatTensor(X_test), torch.FloatTensor(y_test))

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # Model initialization
    model = LSTMModel(input_size, hidden_size, num_layers, output_size)
    model.to(device)

    # Loss and optimizer
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # Training
    print("Starting training...")
    train_losses = train_model(model, train_loader, criterion, optimizer, num_epochs, device)

    # Validation
    val_loss = validate_model(model, test_loader, criterion, device)
    print(f"Final validation loss: {val_loss:.4f}")

    # Save model
    save_model(model, "models/lstm_model.pth")

    # Plot training loss
    import matplotlib.pyplot as plt
    plt.plot(train_losses)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Loss')
    plt.savefig('plots/training_loss.png')
    plt.show()

if __name__ == "__main__":
    main()

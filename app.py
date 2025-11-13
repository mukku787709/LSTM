import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import torch
import os
import time
from datetime import datetime
import sys

# Add src directory to path
sys.path.append('src')
from data_loader import TimeSeriesDataLoader
from model import LSTMModel, TimeSeriesPredictor
from evaluate import statistical_analysis, evaluate_model, plot_predictions, forecast_future

# Set page configuration
st.set_page_config(
    page_title="Time Series Forecasting with PyTorch LSTM",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .section-header {
        font-size: 1.5rem;
        font-weight: bold;
        color: #2c3e50;
        margin-top: 1rem;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
        margin: 0.5rem 0;
    }
    .success-message {
        background-color: #d4edda;
        color: #155724;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 1px solid #c3e6cb;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

def main():
    st.markdown('<div class="main-header">📈 Time Series Forecasting with PyTorch LSTM</div>', unsafe_allow_html=True)

    # Sidebar
    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Go to", [
        "Home",
        "Data Upload & Exploration",
        "Model Training",
        "Predictions & Analysis",
        "About"
    ])

    # Initialize session state
    if 'data_loaded' not in st.session_state:
        st.session_state.data_loaded = False
    if 'model_trained' not in st.session_state:
        st.session_state.model_trained = False
    if 'data_loader' not in st.session_state:
        st.session_state.data_loader = None
    if 'model' not in st.session_state:
        st.session_state.model = None
    if 'predictor' not in st.session_state:
        st.session_state.predictor = None

    if page == "Home":
        show_home()
    elif page == "Data Upload & Exploration":
        show_data_upload()
    elif page == "Model Training":
        show_model_training()
    elif page == "Predictions & Analysis":
        show_predictions()
    elif page == "About":
        show_about()

def show_home():
    st.markdown("""
    ## Welcome to Time Series Forecasting App

    This application combines deep learning with statistical analysis to provide comprehensive time series forecasting capabilities.

    ### Features:
    - 📊 **Interactive Data Exploration**: Upload your CSV data and explore patterns, trends, and seasonality
    - 🧠 **Deep Learning Models**: Train PyTorch LSTM models for accurate forecasting
    - 📈 **Statistical Analysis**: Comprehensive statistical tests and visualizations
    - 🔮 **Future Predictions**: Generate multi-step ahead forecasts
    - 📱 **User-Friendly Interface**: Streamlit-powered web application

    ### Getting Started:
    1. **Upload Data**: Go to "Data Upload & Exploration" and upload your time series CSV file
    2. **Explore**: Analyze your data with interactive visualizations and statistical tests
    3. **Train Model**: Configure and train an LSTM model on your data
    4. **Predict**: Generate forecasts and analyze model performance

    ### Sample Dataset:
    If you don't have data, you can use the "Air Passengers" dataset (monthly airline passenger numbers from 1949-1960) which is included in the repository.
    """)

    # Quick stats
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Data Status", "Ready" if st.session_state.data_loaded else "Not Loaded")
    with col2:
        st.metric("Model Status", "Trained" if st.session_state.model_trained else "Not Trained")
    with col3:
        st.metric("Framework", "PyTorch LSTM")

def show_data_upload():
    st.markdown('<div class="section-header">📊 Data Upload & Exploration</div>', unsafe_allow_html=True)

    # File upload
    st.subheader("Upload Your Data")
    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")

    # Default dataset option
    use_sample_data = st.checkbox("Use sample Air Passengers dataset")

    if uploaded_file is not None or use_sample_data:
        try:
            if uploaded_file is not None:
                # Load uploaded data
                df = pd.read_csv(uploaded_file)
                data_path = None  # We'll work with the dataframe directly
                st.success("Data uploaded successfully!")
            else:
                # Load sample data
                data_path = "data/AirPassengers.csv"
                if os.path.exists(data_path):
                    df = pd.read_csv(data_path)
                    st.success("Sample dataset loaded successfully!")
                else:
                    st.error("Sample dataset not found. Please upload your own CSV file.")
                    return

            # Data preview
            st.subheader("Data Preview")
            st.dataframe(df.head(), use_container_width=True)

            # Data info
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Rows", len(df))
            with col2:
                st.metric("Columns", len(df.columns))
            with col3:
                st.metric("Data Types", len(df.dtypes.unique()))

            # Column selection
            st.subheader("Configure Time Series")
            date_col = st.selectbox("Select date column (optional)", [None] + list(df.columns))
            target_col = st.selectbox("Select target column", df.columns)

            if target_col:
                # Initialize data loader
                if data_path:
                    loader = TimeSeriesDataLoader(
                        data_path=data_path,
                        target_column=target_col,
                        date_column=date_col
                    )
                    df_full = loader.load_data()
                else:
                    # For uploaded data, create a temporary loader
                    loader = TimeSeriesDataLoader.__new__(TimeSeriesDataLoader)
                    loader.target_column = target_col
                    loader.date_column = date_col
                    loader.data = df[target_col].values.reshape(-1, 1)
                    from sklearn.preprocessing import MinMaxScaler
                    loader.scaler = MinMaxScaler(feature_range=(0, 1))
                    loader.scaled_data = loader.scaler.fit_transform(loader.data)
                    df_full = df

                st.session_state.data_loader = loader
                st.session_state.data_loaded = True
                st.session_state.df = df_full

                # Time series plot
                st.subheader("Time Series Visualization")
                fig = px.line(df_full, x=df_full.index if date_col else range(len(df_full)),
                            y=target_col, title=f"{target_col} Over Time")
                fig.update_layout(xaxis_title="Time", yaxis_title=target_col)
                st.plotly_chart(fig, use_container_width=True)

                # Statistical analysis
                st.subheader("Statistical Analysis")
                if st.button("Run Statistical Analysis"):
                    with st.spinner("Performing statistical analysis..."):
                        # Create plots directory if it doesn't exist
                        os.makedirs('plots', exist_ok=True)

                        # Run analysis
                        original_data = loader.inverse_transform(loader.scaled_data).flatten()
                        statistical_analysis(original_data, f"{target_col} Analysis")

                        st.success("Statistical analysis completed! Check the plots directory for visualizations.")

                        # Display basic stats
                        col1, col2, col3, col4 = st.columns(4)
                        with col1:
                            st.metric("Mean", f"{np.mean(original_data):.2f}")
                        with col2:
                            st.metric("Std Dev", f"{np.std(original_data):.2f}")
                        with col3:
                            st.metric("Min", f"{np.min(original_data):.2f}")
                        with col4:
                            st.metric("Max", f"{np.max(original_data):.2f}")

        except Exception as e:
            st.error(f"Error loading data: {str(e)}")

def show_model_training():
    st.markdown('<div class="section-header">🧠 Model Training</div>', unsafe_allow_html=True)

    if not st.session_state.data_loaded:
        st.warning("Please upload and configure your data first in the 'Data Upload & Exploration' section.")
        return

    st.subheader("Model Configuration")

    col1, col2 = st.columns(2)
    with col1:
        seq_length = st.slider("Sequence Length", 6, 24, 12)
        hidden_size = st.slider("Hidden Size", 32, 128, 64)
        num_layers = st.slider("Number of Layers", 1, 4, 2)

    with col2:
        batch_size = st.slider("Batch Size", 16, 64, 32)
        num_epochs = st.slider("Number of Epochs", 50, 200, 100)
        learning_rate = st.number_input("Learning Rate", 0.0001, 0.01, 0.001, format="%.4f")

    if st.button("Train Model", type="primary"):
        with st.spinner("Training model... This may take a few minutes."):
            try:
                # Prepare data
                loader = st.session_state.data_loader
                train_data, test_data = loader.preprocess_data()
                X_train, y_train = loader.get_train_sequences()
                X_test, y_test = loader.get_test_sequences()

                # Create data loaders
                from torch.utils.data import DataLoader, TensorDataset
                train_dataset = TensorDataset(torch.FloatTensor(X_train), torch.FloatTensor(y_train))
                train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

                # Initialize model
                device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
                model = LSTMModel(input_size=1, hidden_size=hidden_size, num_layers=num_layers, output_size=1)
                model.to(device)

                # Training
                criterion = torch.nn.MSELoss()
                optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

                # Progress bar
                progress_bar = st.progress(0)
                status_text = st.empty()
                loss_plot = st.empty()

                losses = []

                for epoch in range(num_epochs):
                    epoch_loss = 0.0

                    for X_batch, y_batch in train_loader:
                        X_batch, y_batch = X_batch.to(device), y_batch.to(device)

                        outputs = model(X_batch)
                        loss = criterion(outputs, y_batch)

                        optimizer.zero_grad()
                        loss.backward()
                        optimizer.step()

                        epoch_loss += loss.item()

                    avg_epoch_loss = epoch_loss / len(train_loader)
                    losses.append(avg_epoch_loss)

                    # Update progress
                    progress = (epoch + 1) / num_epochs
                    progress_bar.progress(progress)
                    status_text.text(f"Epoch {epoch+1}/{num_epochs} - Loss: {avg_epoch_loss:.4f}")

                    # Update loss plot every 10 epochs
                    if (epoch + 1) % 10 == 0:
                        fig = px.line(y=losses, title="Training Loss")
                        fig.update_layout(xaxis_title="Epoch", yaxis_title="Loss")
                        loss_plot.plotly_chart(fig)

                # Save model
                os.makedirs('models', exist_ok=True)
                torch.save(model.state_dict(), 'models/lstm_model.pth')

                # Store in session state
                st.session_state.model = model
                st.session_state.predictor = TimeSeriesPredictor(model, device)
                st.session_state.model_trained = True

                st.success("Model trained successfully!")

                # Final loss plot
                fig = px.line(y=losses, title="Final Training Loss")
                fig.update_layout(xaxis_title="Epoch", yaxis_title="Loss")
                st.plotly_chart(fig)

            except Exception as e:
                st.error(f"Training failed: {str(e)}")

def show_predictions():
    st.markdown('<div class="section-header">🔮 Predictions & Analysis</div>', unsafe_allow_html=True)

    if not st.session_state.model_trained:
        st.warning("Please train a model first in the 'Model Training' section.")
        return

    st.subheader("Model Evaluation")

    if st.button("Evaluate Model"):
        with st.spinner("Evaluating model..."):
            try:
                loader = st.session_state.data_loader
                predictor = st.session_state.predictor

                # Get test data
                X_test, y_test = loader.get_test_sequences()
                X_test = torch.FloatTensor(X_test)
                y_test = torch.FloatTensor(y_test)

                # Evaluate
                results = evaluate_model(
                    st.session_state.model,
                    X_test, y_test,
                    loader.scaler,
                    predictor.device
                )

                # Display metrics
                st.subheader("Performance Metrics")
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("MSE", f"{results['mse']:.4f}")
                with col2:
                    st.metric("RMSE", f"{results['rmse']:.4f}")
                with col3:
                    st.metric("MAE", f"{results['mae']:.4f}")

                # Plot predictions
                fig = px.line(title="Test Set Predictions")
                fig.add_trace(go.Scatter(y=results['actual'], name="Actual", mode="lines"))
                fig.add_trace(go.Scatter(y=results['predictions'], name="Predicted", mode="lines"))
                fig.update_layout(xaxis_title="Time Steps", yaxis_title="Value")
                st.plotly_chart(fig, use_container_width=True)

            except Exception as e:
                st.error(f"Evaluation failed: {str(e)}")

    st.subheader("Future Forecasting")

    steps_ahead = st.slider("Steps to forecast ahead", 1, 24, 12)

    if st.button("Generate Forecast"):
        with st.spinner("Generating forecast..."):
            try:
                loader = st.session_state.data_loader
                predictor = st.session_state.predictor

                # Get last sequence
                last_sequence = torch.FloatTensor(loader.scaled_data[-12:].flatten())

                # Generate forecast
                forecast = forecast_future(predictor, last_sequence, steps_ahead, loader.scaler)

                # Display forecast
                st.subheader(f"Forecast for Next {steps_ahead} Steps")
                forecast_df = pd.DataFrame({
                    'Step': range(1, steps_ahead + 1),
                    'Forecasted Value': forecast
                })
                st.dataframe(forecast_df, use_container_width=True)

                # Plot forecast
                original_data = loader.inverse_transform(loader.scaled_data).flatten()
                fig = go.Figure()
                fig.add_trace(go.Scatter(y=original_data, name="Historical Data", mode="lines"))
                future_indices = range(len(original_data), len(original_data) + steps_ahead)
                fig.add_trace(go.Scatter(x=future_indices, y=forecast, name="Forecast", mode="lines", line=dict(dash='dash')))
                fig.update_layout(
                    title="Historical Data and Future Forecast",
                    xaxis_title="Time Steps",
                    yaxis_title="Value"
                )
                st.plotly_chart(fig, use_container_width=True)

            except Exception as e:
                st.error(f"Forecasting failed: {str(e)}")

def show_about():
    st.markdown('<div class="section-header">ℹ️ About</div>', unsafe_allow_html=True)

    st.markdown("""
    ## Time Series Forecasting with PyTorch LSTM

    This application demonstrates the integration of deep learning and statistical methods for time series forecasting.

    ### Technologies Used:
    - **PyTorch**: Deep learning framework for LSTM model
    - **Streamlit**: Web application framework
    - **Plotly**: Interactive visualizations
    - **Statsmodels**: Statistical analysis
    - **Scikit-learn**: Data preprocessing

    ### Features:
    - Interactive data upload and exploration
    - Statistical analysis with stationarity tests
    - Configurable LSTM model training
    - Performance evaluation and visualization
    - Multi-step ahead forecasting

    ### Model Architecture:
    - Long Short-Term Memory (LSTM) networks
    - Configurable hidden layers and sizes
    - Dropout regularization
    - Adam optimization

    ### Statistical Analysis:
    - Augmented Dickey-Fuller test for stationarity
    - Autocorrelation (ACF) and Partial Autocorrelation (PACF) plots
    - Rolling statistics
    - Seasonal decomposition

    For more information, check the README.md file in the project repository.
    """)

if __name__ == "__main__":
    main()

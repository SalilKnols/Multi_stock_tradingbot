import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import os
import sys

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from models.lstm_model import TradingLSTM

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')
MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models')

class TimeSeriesDataset(Dataset):
    def __init__(self, x_tensor, y_tensor):
        self.features = x_tensor
        self.targets = y_tensor
    
    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return self.features[idx], self.targets[idx]



def create_sequences(data_df, feature_cols, target_col, seq_len):
    features = data_df[feature_cols].values
    targets = data_df[target_col].values

    X, y = [], []
    for i in range(len(data_df) - seq_len):
        X.append(features[i:(i + seq_len)])
        y.append(targets[i + seq_len - 1]) # Target for the last step in sequence

    return np.array(X), np.array(y)

def train_model(epochs=1000, batch_size=32, seq_len=30):
    # USE HOURLY DATA (2 YEARS -> ~5000 samples)
    data_path = os.path.join(DATA_DIR, "training_data_hourly.parquet")
    if not os.path.exists(data_path):
        print("Data not found. Run strategies/dataset_generator.py first.")
        return

    print("Loading Hourly data...")
    df = pd.read_parquet(data_path)
    
    # Normalize features
    feature_cols = [c for c in df.columns if c not in ['datetime', 'date', 'target_close', 'target_direction']]
    
    # FORCE feature list to match Backtester (20 dims)
    allowed_features = [
        'close', 'high', 'low', 'open', 'volume', 
        'vix_close', 'sigma', 
        'rsi', 'macd', 'macd_signal', 
        'bb_upper', 'bb_mid', 'bb_lower', 
        'sma_50', 'sma_200', 'log_returns', 
        'ce_atm_price', 'pe_atm_price', 'ce_otm_price', 'pe_otm_price'
    ]
    
    # Intersection to be safe
    # Ensure order matches too!
    actual_features = [c for c in allowed_features if c in feature_cols]
    
    print(f"DEBUG: Training Features ({len(actual_features)}): {actual_features}")
    
    # Simple MinMax scaling
    for col in actual_features:
        df[col] = (df[col] - df[col].min()) / (df[col].max() - df[col].min() + 1e-8)
    
    # Prepare Sequences
    X, y = create_sequences(df, actual_features, 'target_direction', seq_len)
    
    # Split
    train_size = int(len(X) * 0.8)
    X_train, X_test = X[:train_size], X[train_size:]
    y_train, y_test = y[:train_size], y[train_size:]
    
    # Tensors
    X_train = torch.tensor(X_train).float()
    y_train = torch.tensor(y_train).float()
    X_test = torch.tensor(X_test).float()
    y_test = torch.tensor(y_test).float()
    
    # Dataset
    train_dataset = TimeSeriesDataset(X_train, y_train)
    test_dataset = TimeSeriesDataset(X_test, y_test)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    # Model
    print(f"Input Dim: {len(actual_features)}")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = TradingLSTM(input_dim=len(actual_features), hidden_dim=128, output_dim=1, num_layers=2).to(device)
    
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    best_loss = float('inf')
    
    print(f"Using device: {device}")
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            
            optimizer.zero_grad()
            output = model(X)
            loss = criterion(output.squeeze(), y)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()

        # Validation
        model.eval()
        val_loss = 0
        correct = 0
        total = 0
        with torch.no_grad():
            for X, y in test_loader:
                X, y = X.to(device), y.to(device)
                output = model(X)
                loss = criterion(output.squeeze(), y)
                val_loss += loss.item()
                
                predicted = (output.squeeze() > 0.0).float()
                total += y.size(0)
                correct += (predicted == y).sum().item()

        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(test_loader)
        accuracy = correct / total

        print(f"Epoch {epoch+1}/{epochs} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Acc: {accuracy:.4f}")
        
        if avg_val_loss < best_loss:
            best_loss = avg_val_loss
            torch.save(model.state_dict(), os.path.join(MODEL_DIR, "best_lstm_model.pth"))
            print("Saved Best Model")

if __name__ == "__main__":
    train_model()

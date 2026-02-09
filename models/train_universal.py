"""
Train Universal LSTM Model for Multi-Stock Trading

This model is trained on combined data from all 19 stocks (~92K samples)
and learns universal patterns that work across any stock.
"""

import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import argparse
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from models.lstm_model import TradingLSTM
from sklearn.model_selection import train_test_split


def load_multi_stock_data():
    """Load the multi-stock training dataset."""
    data_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 
                               'data', 'multi_stock_training.parquet')
    
    print(f"Loading multi-stock dataset from: {data_path}")
    df = pd.read_parquet(data_path)
    
    print(f"Dataset shape: {df.shape}")
    print(f"Stocks: {df['symbol'].nunique() if 'symbol' in df.columns else 'N/A'}")
    
    return df


def prepare_sequences(df, sequence_length=30):
    """
    Prepare sequences for LSTM training.
    Groups by stock to ensure sequences don't cross stock boundaries.
    """
    # Feature columns (same as single-stock model but extended)
    feature_cols = [
        'close', 'high', 'low', 'open', 'volume',
        'rsi', 'macd', 'macd_signal',
        'bb_upper', 'bb_mid', 'bb_lower',
        'sma_50', 'sma_200',
        'returns_1h', 'returns_24h', 'log_returns',
        'volume_ratio', 'atr_pct',
        'pct_from_high_20', 'pct_from_low_20',
        'pct_from_sma50', 'pct_from_sma200',
        'price_momentum_14', 'body_size'
    ]
    
    # Filter to available columns
    available_cols = [c for c in feature_cols if c in df.columns]
    print(f"\nUsing {len(available_cols)} features:")
    print(available_cols)
    
    X_sequences = []
    y_labels = []
    
    # Process by stock to keep continuity
    if 'symbol' in df.columns:
        for symbol in df['symbol'].unique():
            stock_df = df[df['symbol'] == symbol].copy()
            
            # Normalize features for this stock
            for col in available_cols:
                min_val = stock_df[col].min()
                max_val = stock_df[col].max()
                if max_val - min_val > 1e-8:
                    stock_df[col] = (stock_df[col] - min_val) / (max_val - min_val)
                else:
                    stock_df[col] = 0.0
            
            # Create sequences
            data = stock_df[available_cols].values
            targets = stock_df['target_direction'].values
            
            for i in range(sequence_length, len(data)):
                X_sequences.append(data[i-sequence_length:i])
                y_labels.append(targets[i])
    else:
        # No symbol column, process as single dataset
        # Normalize
        for col in available_cols:
            min_val = df[col].min()
            max_val = df[col].max()
            if max_val - min_val > 1e-8:
                df[col] = (df[col] - min_val) / (max_val - min_val)
            else:
                df[col] = 0.0
        
        data = df[available_cols].values
        targets = df['target_direction'].values
        
        for i in range(sequence_length, len(data)):
            X_sequences.append(data[i-sequence_length:i])
            y_labels.append(targets[i])
    
    return np.array(X_sequences), np.array(y_labels), len(available_cols)


def train_model(epochs=200, batch_size=64, learning_rate=0.002):
    """Train the universal LSTM model."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")
    
    # Load data
    df = load_multi_stock_data()
    
    # Prepare sequences
    print("\nPreparing sequences...")
    X, y, input_dim = prepare_sequences(df, sequence_length=30)
    
    print(f"Sequences shape: {X.shape}")
    print(f"Labels shape: {y.shape}")
    print(f"Input dimensions: {input_dim}")
    
    # Split train/val
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, shuffle=True)
    
    # Convert to tensors
    X_train = torch.FloatTensor(X_train).to(device)
    y_train = torch.FloatTensor(y_train).to(device)
    X_val = torch.FloatTensor(X_val).to(device)
    y_val = torch.FloatTensor(y_val).to(device)
    
    # Calculate class weights
    num_pos = (y_train == 1).sum().item()
    num_neg = (y_train == 0).sum().item()
    pos_weight = torch.tensor([(num_neg / num_pos) * 1.3]).to(device)  # Moderate weight
    print(f"\nClass Balance: Pos={num_pos}, Neg={num_neg}, Weight={pos_weight.item():.2f}")
    
    # Initialize model
    model = TradingLSTM(input_dim=input_dim, hidden_dim=128, output_dim=1, num_layers=2).to(device)
    
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    
    # Training loop
    print(f"\nStarting training for {epochs} epochs...")
    best_loss = float('inf')
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        
        # Mini-batch training
        for i in range(0, len(X_train), batch_size):
            batch_X = X_train[i:i+batch_size]
            batch_y = y_train[i:i+batch_size]
            
            optimizer.zero_grad()
            output = model(batch_X).squeeze()
            loss = criterion(output, batch_y)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        avg_loss = total_loss / (len(X_train) / batch_size)
        
        # Validation
        if (epoch + 1) % 10 == 0:
            model.eval()
            with torch.no_grad():
                val_output = model(X_val).squeeze()
                val_loss = criterion(val_output, y_val).item()
                
                # Accuracy
                predicted = (val_output > 0.0).float()
                correct = (predicted == y_val).sum().item()
                accuracy = correct / len(y_val)
                
                print(f"Epoch {epoch+1}/{epochs} | Train Loss: {avg_loss:.4f} | Val Loss: {val_loss:.4f} | Acc: {accuracy:.4f}")
                
                # Save best model
                if val_loss < best_loss:
                    best_loss = val_loss
                    model_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 
                                               'models', 'universal_stock_model.pth')
                    torch.save(model.state_dict(), model_path)
    
    print(f"\n✅ Training complete! Best model saved.")
    print(f"Input Dim: {input_dim} (universal features)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=0.002)
    args = parser.parse_args()
    
    train_model(epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.lr)

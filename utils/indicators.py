import pandas as pd
import numpy as np

def calculate_rsi(series, period=14):
    """Relative Strength Index (RSI)"""
    delta = series.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi

def calculate_macd(series, fast=12, slow=26, signal=9):
    """Moving Average Convergence Divergence (MACD)"""
    fast_ema = series.ewm(span=fast, adjust=False).mean()
    slow_ema = series.ewm(span=slow, adjust=False).mean()
    macd = fast_ema - slow_ema
    signal_line = macd.ewm(span=signal, adjust=False).mean()
    return macd, signal_line

def calculate_bollinger_bands(series, period=20, std_dev=2):
    """Bollinger Bands"""
    sma = series.rolling(window=period).mean()
    std = series.rolling(window=period).std()
    upper = sma + (std * std_dev)
    lower = sma - (std * std_dev)
    return upper, sma, lower

def add_indicators(df):
    """
    Adds technical indicators to the DataFrame.
    Expects 'close' column.
    """
    if 'close' not in df.columns:
        return df
        
    df['rsi'] = calculate_rsi(df['close'])
    df['macd'], df['macd_signal'] = calculate_macd(df['close'])
    df['bb_upper'], df['bb_mid'], df['bb_lower'] = calculate_bollinger_bands(df['close'])
    
    # Simple Moving Averages
    df['sma_50'] = df['close'].rolling(window=50).mean()
    df['sma_200'] = df['close'].rolling(window=200).mean()
    
    # Returns
    df['log_returns'] = np.log(df['close'] / df['close'].shift(1))
    
    # Target: Next Candle Close (shifted) or simple Up/Down
    df['target_close'] = df['close'].shift(-1)
    df['target_direction'] = (df['close'].shift(-1) > df['close']).astype(int)
    
    return df

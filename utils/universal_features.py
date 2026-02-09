"""
Universal Feature Engineering for Multi-Stock Trading

This module provides price-independent features that work across
any stock regardless of absolute price (₹100 or ₹10,000).

Key Principles:
1. Use relative/normalized indicators (RSI, % changes)
2. Avoid absolute prices (use price ratios instead)
3. Ensure features are comparable across stocks
"""

import pandas as pd
import numpy as np
import sys
import os

# Add project root
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from utils.indicators import add_indicators


def calculate_universal_features(df, symbol=None):
    """
    Calculate universal features that work on any stock.
    
    Args:
        df: DataFrame with OHLCV data
        symbol: Optional stock symbol (for debugging)
    
    Returns:
        DataFrame with universal features added
    """
    df = df.copy()
    
    # 1. Standard Technical Indicators (already normalized 0-100)
    df = add_indicators(df)  # RSI, MACD, Bollinger Bands, etc.
    
    # 2. Percentage-Based Price Features (price-independent)
    df['pct_from_high_20'] = (df['high'].rolling(20).max() - df['close']) / df['close']
    df['pct_from_low_20'] = (df['close'] - df['low'].rolling(20).min()) / df['close']
    df['pct_from_sma50'] = (df['close'] - df['sma_50']) / df['sma_50']
    df['pct_from_sma200'] = (df['close'] - df['sma_200']) / df['sma_200']
    
    # 3. Returns (inherently normalized)
    df['returns_1h'] = df['close'].pct_change(1)
    df['returns_3h'] = df['close'].pct_change(3)
    df['returns_6h'] = df['close'].pct_change(6)
    df['returns_24h'] = df['close'].pct_change(24)
    
    # 4. Volume Ratio (relative to avg)
    df['volume_ratio'] = df['volume'] / df['volume'].rolling(20).mean()
    df['volume_spike'] = (df['volume'] > df['volume'].rolling(20).mean() * 1.5).astype(int)
    
    # 5. Volatility (ATR as % of price)
    high_low = df['high'] - df['low']
    high_close = np.abs(df['high'] - df['close'].shift())
    low_close = np.abs(df['low'] - df['close'].shift())
    true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df['atr'] = true_range.rolling(14).mean()
    df['atr_pct'] = df['atr'] / df['close']  # ATR as % of price
    
    # 6. Momentum Indicators (price-independent)
    df['price_momentum_14'] = df['close'] / df['close'].shift(14) - 1
    df['ema_crossover'] = ((df['close'] > df['sma_50']) & 
                            (df['close'].shift(1) <= df['sma_50'].shift(1))).astype(int)
    
    # 7. Candle Pattern Features (normalized)
    df['body_size'] = np.abs(df['close'] - df['open']) / df['open']
    df['upper_shadow'] = (df['high'] - np.maximum(df['close'], df['open'])) / np.maximum(df['close'], df['open']).replace(0, 1)
    df['lower_shadow'] = (np.minimum(df['close'], df['open']) - df['low']) / np.minimum(df['close'], df['open']).replace(0, 1)
    
    # Add symbol column (optional, for tracking in combined dataset)
    if symbol:
        df['symbol'] = symbol
    
    # Only drop rows where essential features are NaN (not all features)
    essential_cols = ['close', 'rsi', 'volume', 'sma_50', 'sma_200']
    df.dropna(subset=essential_cols, inplace=True)
    
    return df


def get_feature_columns():
    """
    Returns list of universal feature columns to use for model training.
    These are the same features used in the original single-stock model
    but extended with universal price-independent indicators.
    """
    return [
        # Price (normalized via MinMax in dataset_generator)
        'close', 'high', 'low', 'open',
        
        # Volume
        'volume', 'volume_ratio', 'volume_spike',
        
        # Technical Indicators (0-100 scale)
        'rsi', 'macd', 'macd_signal',
        
        # Bollinger Bands (will be normalized)
        'bb_upper', 'bb_mid', 'bb_lower',
        
        # Moving Averages (will be normalized)
        'sma_50', 'sma_200',
        
        # Returns (already %)
        'returns_1h', 'returns_3h', 'returns_6h', 'returns_24h', 'log_returns',
        
        # Volatility
        'atr_pct',
        
        # Relative Position
        'pct_from_high_20', 'pct_from_low_20',
        'pct_from_sma50', 'pct_from_sma200',
        
        # Momentum
        'price_momentum_14', 'ema_crossover',
        
        # Candle Patterns
        'body_size', 'upper_shadow', 'lower_shadow'
    ]


if __name__ == "__main__":
    # Test universal features on a single stock
    from utils.data_loader import fetch_data
    
    print("Testing Universal Feature Engineering...")
    df = fetch_data("^NSEI", period="90d", interval="1h")
    
    if df is not None:
        df_features = calculate_universal_features(df, symbol="^NSEI")
        features = get_feature_columns()
        
        print(f"\nOriginal Shape: {df.shape}")
        print(f"Feature Shape: {df_features.shape}")
        print(f"\nUniversal Features ({len(features)}):")
        for feat in features:
            if feat in df_features.columns:
                print(f"  ✅ {feat}")
            else:
                print(f"  ❌ {feat} (missing)")
        
        print(f"\nSample Statistics:")
        print(df_features[features[:10]].describe())
    else:
        print("Failed to fetch test data")

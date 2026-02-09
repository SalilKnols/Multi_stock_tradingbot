"""
Multi-Stock Dataset Generator

Combines data from all 20 stocks into a single unified training dataset
for the universal LSTM model.

Key Features:
1. Universal feature engineering (price-independent)
2. Smart labeling (0.1% barrier for all stocks)
3. Combined dataset (~95,000 samples from 19 stocks)
"""

import pandas as pd
import numpy as np
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from utils.data_loader import fetch_multi_stock_data
from utils.universal_features import calculate_universal_features, get_feature_columns
from strategies.stock_universe import STOCK_UNIVERSE

# Smart Labeling: 0.1% barrier (same as optimized single-stock strategy)
BARRIER_THRESHOLD = 0.001


def generate_multi_stock_dataset(symbols=None, period="730d", interval="1h", save=True):
    """
    Generate combined training dataset from multiple stocks.
    
    Args:
        symbols: List of stock symbols (default: STOCK_UNIVERSE)
        period: Data period
        interval: Data interval
        save: Save combined dataset to file
    
    Returns:
        DataFrame with combined data from all stocks
    """
    if symbols is None:
        symbols = STOCK_UNIVERSE
    
    print(f"\n{'='*70}")
    print(f"MULTI-STOCK DATASET GENERATION")
    print(f"{'='*70}")
    print(f"Stocks: {len(symbols)}")
    print(f"Period: {period}, Interval: {interval}")
    print(f"Barrier Threshold: {BARRIER_THRESHOLD} (0.1%)")
    print(f"{'='*70}\n")
    
    # Step 1: Fetch all stock data
    print("Step 1: Fetching stock data...")
    stock_data = fetch_multi_stock_data(symbols, period=period, interval=interval, save=False)
    
    if not stock_data:
        print("❌ No data fetched!")
        return None
    
    # Step 2: Process each stock
    print("\nStep 2: Processing features and labels...")
    all_data = []
    
    for i, (symbol, df) in enumerate(stock_data.items(), 1):
        try:
            print(f"[{i}/{len(stock_data)}] Processing {symbol:20s}...", end=" ")
            
            # Add universal features
            df = calculate_universal_features(df, symbol=symbol)
            
            if df.empty:
                print("❌ Empty after features")
                continue
            
            # Smart Labeling: Target = 1 if next close > current close * 1.001
            df['target_close'] = df['close'].shift(-1)
            df['target_direction'] = (df['target_close'] > df['close'] * (1 + BARRIER_THRESHOLD)).astype(int)
            
            # Drop last row (no future target)
            df = df[:-1]
            
            # Verify target balance
            pos_count = (df['target_direction'] == 1).sum()
            neg_count = (df['target_direction'] == 0).sum()
            balance = pos_count / (pos_count + neg_count) if (pos_count + neg_count) > 0 else 0
            
            print(f"✅ {len(df):4d} rows | Target: {balance:.1%} positive")
            
            all_data.append(df)
            
        except Exception as e:
            print(f"❌ Error: {e}")
    
    # Step 3: Combine all stocks
    print(f"\nStep 3: Combining {len(all_data)} stocks...")
    combined = pd.concat(all_data, ignore_index=True)
    
    # Shuffle to mix stocks (prevents model from learning stock-specific patterns)
    combined = combined.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Step 4: Summary statistics
    print(f"\n{'='*70}")
    print(f"DATASET SUMMARY")
    print(f"{'='*70}")
    print(f"Total Samples: {len(combined):,}")
    print(f"Features: {len(get_feature_columns())}")
    
    # Target distribution
    pos_total = (combined['target_direction'] == 1).sum()
    neg_total = (combined['target_direction'] == 0).sum()
    print(f"\nTarget Distribution:")
    print(f"  Positive (Trend): {pos_total:,} ({pos_total/len(combined):.1%})")
    print(f"  Negative (No Trend): {neg_total:,} ({neg_total/len(combined):.1%})")
    print(f"  Class Balance Ratio: {neg_total/pos_total:.2f}:1")
    
    # Stocks represented
    if 'symbol' in combined.columns:
        print(f"\nStocks in Dataset: {combined['symbol'].nunique()}")
        print(combined['symbol'].value_counts())
    
    print(f"{'='*70}\n")
    
    # Step 5: Save
    if save:
        save_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            'data',
            'multi_stock_training.parquet'
        )
        combined.to_parquet(save_path, index=False)
        print(f"✅ Dataset saved to: {save_path}")
    
    return combined


if __name__ == "__main__":
    # Generate the multi-stock dataset
    dataset = generate_multi_stock_dataset(
        symbols=STOCK_UNIVERSE,
        period="730d",
        interval="1h",
        save=True
    )
    
    if dataset is not None:
        print(f"\n✅ Multi-Stock Dataset Generation Complete!")
        print(f"Ready for training: {len(dataset):,} samples")
    else:
        print("\n❌ Dataset generation failed")

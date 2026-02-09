"""
Fetch all 20 stocks for multi-stock trading
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from utils.data_loader import fetch_multi_stock_data
from strategies.stock_universe import STOCK_UNIVERSE

if __name__ == "__main__":
    print("Fetching ALL 20 stocks for Multi-Stock Scanner...")
    print(f"Stocks: {STOCK_UNIVERSE}\n")
    
    # Fetch 730 days of hourly data for all stocks
    data = fetch_multi_stock_data(
        symbols=STOCK_UNIVERSE,
        period="730d",
        interval="1h",
        save=True
    )
    
    print("\n✅ Data fetch complete!")
    print(f"Successfully fetched: {len(data)}/{len(STOCK_UNIVERSE)} stocks")
    
    # Summary
    for symbol, df in data.items():
        print(f"{symbol:20s}: {df.shape[0]:4d} rows × {df.shape[1]} cols")

import yfinance as yf
import pandas as pd
import os
from datetime import datetime, timedelta

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')

def fetch_data(ticker_symbol, period="59d", interval="1m"):
    """
    Fetches historical data for a given ticker from yfinance.
    Handles the 7-day limit for 1m data by fetching in chunks.
    
    Args:
        ticker_symbol (str): The ticker symbol (e.g., '^NSEI').
        period (str): The data period (default: "59d").
        interval (str): The data interval (default: "1m").
        
    Returns:
        pd.DataFrame: The historical data.
    """
    print(f"Fetching {period} of {interval} data for {ticker_symbol}...")
    
    # If interval is not 1m, standard fetch works fine usually (up to limits)
    if interval != "1m":
        try:
            ticker = yf.Ticker(ticker_symbol)
            df = ticker.history(period=period, interval=interval)
            if not df.empty:
                df.reset_index(inplace=True)
                df.columns = [c.lower() for c in df.columns]
                df.rename(columns={'date': 'datetime', 'stock splits': 'splits'}, inplace=True)
                if 'datetime' in df.columns:
                    df['datetime'] = pd.to_datetime(df['datetime']).dt.tz_localize(None)
                print(f"Successfully fetched {len(df)} rows.")
                return df
        except Exception as e:
            print(f"Error fetching data: {e}")
            return None

    # For 1m data, we need to chunk by 7 days
    end_date = datetime.now()
    start_date = end_date - timedelta(days=29) # Yahoo Finance limit for 1m data is 30 days
    
    all_dfs = []
    current_start = start_date
    
    while current_start < end_date:
        current_end = current_start + timedelta(days=7)
        if current_end > end_date:
            current_end = end_date
            
        print(f"  Downloading chunk: {current_start.date()} to {current_end.date()}")
        try:
            df = yf.download(
                ticker_symbol, 
                start=current_start, 
                end=current_end, 
                interval="1m", 
                progress=False
            )
            
            if not df.empty:
                all_dfs.append(df)
        except Exception as e:
            print(f"  Failed chunk: {e}")
            
        current_start = current_end
        
    if not all_dfs:
        print(f"Warning: No data found for {ticker_symbol}.")
        return None
        
    # Concatenate all chunks
    full_df = pd.concat(all_dfs)
    
    # Handle MultiIndex columns (yfinance often returns (Price, Ticker))
    if isinstance(full_df.columns, pd.MultiIndex):
        full_df.columns = full_df.columns.get_level_values(0)
    
    # Clean up
    full_df.reset_index(inplace=True)
    full_df.columns = [str(c).lower() for c in full_df.columns]
    full_df.rename(columns={'date': 'datetime', 'stock splits': 'splits', 'adj close': 'adj_close'}, inplace=True)
    
    # Remove duplicates
    full_df.drop_duplicates(subset=['datetime'], inplace=True)
    full_df.sort_values(by='datetime', inplace=True)
    
    # Remove timezone
    if 'datetime' in full_df.columns:
        full_df['datetime'] = pd.to_datetime(full_df['datetime']).dt.tz_localize(None)

    print(f"Successfully fetched {len(full_df)} rows (Chunked).")
    return full_df

def save_data(df, filename):
    """Saves DataFrame to Parquet format."""
    if df is not None:
        filepath = os.path.join(DATA_DIR, filename)
        df.to_parquet(filepath, index=False)
        print(f"Data saved to {filepath}")

if __name__ == "__main__":
    # NIFTY 50
    nifty_df = fetch_data("^NSEI", period="59d", interval="1m") # yfinance 1m limit is usually 60 days
    # If we need more, we might need hourly for long term pattern or stitching
    # For now, let's grab what we can. 1m data is crucial for intraday simulation.
    save_data(nifty_df, "nifty_1m.parquet")

    # BANK NIFTY
    banknifty_df = fetch_data("^NSEBANK", period="59d", interval="1m")
    save_data(banknifty_df, "banknifty_1m.parquet")
    
    # Also fetch daily data for longer history (Trend analysis)
    nifty_daily = fetch_data("^NSEI", period="10y", interval="1d")
    save_data(nifty_daily, "nifty_1d.parquet")
    
    banknifty_daily = fetch_data("^NSEBANK", period="10y", interval="1d")
    save_data(banknifty_daily, "banknifty_1d.parquet")
    
    # HOURLY DATA (730 Days - Max for yfinance)
    # This provides ~5000 candles for better DL training than Daily
    nifty_1h = fetch_data("^NSEI", period="730d", interval="1h")
    save_data(nifty_1h, "nifty_1h.parquet")
    
    banknifty_1h = fetch_data("^NSEBANK", period="730d", interval="1h")
    save_data(banknifty_1h, "banknifty_1h.parquet")
    
    # VIX Hourly
    vix_1h = fetch_data("^INDIAVIX", period="730d", interval="1h")
    save_data(vix_1h, "indiavix_1h.parquet")

def fetch_multi_stock_data(symbols, period="730d", interval="1h", save=True):
    """
    Fetch data for multiple stocks in parallel.
    
    Args:
        symbols (list): List of stock symbols (e.g., ['RELIANCE.NS', 'TCS.NS'])
        period (str): Data period (default: "730d")
        interval (str): Data interval (default: "1h")
        save (bool): Whether to save individual stock data to files
    
    Returns:
        dict: {symbol -> DataFrame} mapping
    """
    print(f"\n{'='*60}")
    print(f"MULTI-STOCK DATA FETCH")
    print(f"Symbols: {len(symbols)} stocks")
    print(f"Period: {period}, Interval: {interval}")
    print(f"{'='*60}\n")
    
    data = {}
    failed = []
    
    for i, symbol in enumerate(symbols, 1):
        try:
            print(f"[{i}/{len(symbols)}] Fetching {symbol}...", end=" ")
            
            # Use yfinance download (faster than Ticker.history for single calls)
            df = yf.download(symbol, period=period, interval=interval, progress=False)
            
            if df.empty:
                print("❌ No data")
                failed.append(symbol)
                continue
            
            # Standardize columns
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            
            df.columns = [c.lower() for c in df.columns]
            df.reset_index(inplace=True)
            
            # Rename datetime column
            if 'date' in df.columns:
                df.rename(columns={'date': 'datetime'}, inplace=True)
            
            # Remove timezone
            if 'datetime' in df.columns:
                df['datetime'] = pd.to_datetime(df['datetime']).dt.tz_localize(None)
            
            data[symbol] = df
            print(f"✅ {len(df)} rows")
            
            # Save individual stock data
            if save:
                save_path = os.path.join(DATA_DIR, f"{symbol.replace('.NS', '').replace('^', '')}_{interval}.parquet")
                df.to_parquet(save_path, index=False)
            
        except Exception as e:
            print(f"❌ Error: {e}")
            failed.append(symbol)
    
    print(f"\n{'='*60}")
    print(f"SUMMARY: {len(data)}/{len(symbols)} stocks fetched successfully")
    if failed:
        print(f"Failed: {failed}")
    print(f"{'='*60}\n")
    
    return data


if __name__ == "__main__":
    # Test multi-stock fetching
    import sys
    sys.path.append(os.path.dirname(os.path.dirname(__file__)))
    from strategies.stock_universe import STOCK_UNIVERSE
    
    print("Testing Multi-Stock Data Loader...")
    data = fetch_multi_stock_data(STOCK_UNIVERSE[:5], period="7d", interval="1h")
    
    for symbol, df in data.items():
        print(f"{symbol}: {df.shape}")

import yfinance as yf
import pandas as pd
import os

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')

def fetch_vix(period="5y", interval="1d"):
    """
    Fetches India VIX data.
    
    Args:
        period (str): Data period (default: "5y").
        interval (str): Data interval (default: "1d"). Note: VIX intraday might be limited on yfinance.
        
    Returns:
        pd.DataFrame: DataFrame with VIX Close values.
    """
    print(f"Fetching {period} of {interval} data for INDIAVIX...")
    try:
        # Ticker for India VIX on Yahoo Finance is usually ^INDIAVIX
        ticker = yf.Ticker("^INDIAVIX")
        df = ticker.history(period=period, interval=interval)
        
        if df.empty:
            print("Warning: No data found for ^INDIAVIX.")
            return None
            
        df.reset_index(inplace=True)
        df.columns = [c.lower() for c in df.columns]
        df.rename(columns={'date': 'datetime'}, inplace=True)
        
        if 'datetime' in df.columns:
            df['datetime'] = pd.to_datetime(df['datetime']).dt.tz_localize(None)
            
        # We generally only need the 'close' price for VIX to plug into Black-Scholes
        # But keeping OHLC is fine.
        print(f"Successfully fetched {len(df)} rows of VIX data.")
        return df
    except Exception as e:
        print(f"Error fetching VIX data: {e}")
        return None

if __name__ == "__main__":
    # Fetch Daily VIX (Intraday VIX is often not free/available on YF, so we interpolate daily VIX for minute-level simulation)
    vix_df = fetch_vix(period="10y", interval="1d")
    if vix_df is not None:
        filepath = os.path.join(DATA_DIR, "indiavix_1d.parquet")
        vix_df.to_parquet(filepath, index=False)
        print(f"VIX data saved to {filepath}")

import pandas as pd
import numpy as np
import os
from datetime import timedelta
import sys

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from strategies.black_scholes_pricer import BlackScholesPricer
from utils.indicators import add_indicators

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')

# Smart Labeling Threshold (0.1% move required to be considered a 'Trend')
BARRIER_THRESHOLD = 0.001


def load_and_merge_data():
    """Loads NIFTY 1m data and VIX daily data, merges them."""
    nifty_path = os.path.join(DATA_DIR, "nifty_1m.parquet")
    vix_path = os.path.join(DATA_DIR, "indiavix_1d.parquet")
    
    if not os.path.exists(nifty_path) or not os.path.exists(vix_path):
        print("Data files not found. Run data_loader.py and vix_loader.py first.")
        return None

    print("Loading data...")
    nifty = pd.read_parquet(nifty_path)
    vix = pd.read_parquet(vix_path)
    
    # Process VIX
    # VIX is daily, NIFTY is minute. We need to forward fill VIX to the minutes.
    vix['date'] = vix['datetime'].dt.date
    nifty['date'] = nifty['datetime'].dt.date
    
    # Merge VIX based on date
    # Rename VIX close to 'vix_close'
    vix_clean = vix[['date', 'close']].rename(columns={'close': 'vix_close'})
    
    merged = pd.merge(nifty, vix_clean, on='date', how='left')
    
    # Fill missing VIX (e.g. if VIX data missing for a day, use prev day)
    merged['vix_close'] = merged['vix_close'].ffill()
    merged['vix_close'] = merged['vix_close'].bfill() # just in case start is missing
    
    # Convert VIX from percentage to decimal (e.g., 12 -> 0.12)
    merged['sigma'] = merged['vix_close'] / 100.0
    
    # Add Technical Indicators
    # Add Technical Indicators
    print("Calculating technical indicators...")
    merged = add_indicators(merged)
    
    # SMART LABELING (Barrier Method)
    # 1 if Next Close > Current Close * (1 + Threshold)
    # 0 otherwise (Neutral/Down)
    # Shift(-1) means looking at next candle
    merged['target_close'] = merged['close'].shift(-1)
    merged['target_direction'] = (merged['target_close'] > merged['close'] * (1 + BARRIER_THRESHOLD)).astype(int)
    
    # Drop NaNs created by rolling windows AND the shift
    merged.dropna(inplace=True)
    
    return merged

def generate_synthetic_options(df):
    """
    Generates synthetic option prices for each row.
    Assumption: Weekly expiry (7 days out).
    Strike Selection: ATM, ATM+100, ATM-100.
    """
    pricer = BlackScholesPricer()
    
    # Create empty columns for option prices
    # format: {type}_{strike_offset}_price
    # e.g., ce_atm_price, pe_atm_price, ce_otm_price (ATM+100), pe_otm_price (ATM-100)
    
    new_cols = {
        'ce_atm_price': [],
        'pe_atm_price': [],
        'ce_otm_price': [], # Call Strike = Spot + 100
        'pe_otm_price': []  # Put Strike = Spot - 100
    }
    
    # Vectorizing would be faster, but loop is clearer for "Strike Selection" logic which changes every candle?
    # Actually, Strike Selection usually happens at entry.
    # For training data, we want to know "If I bought an ATM option NOW, what is its price?"
    
    # Vectorized approach:
    # Time to expiry: Fixed 5 days (approx weekly expiry rolling)
    # T = 5 / 365.0
    T = 5.0 / 365.0
    
    # We need to iterate because Strike depends on Spot (rounded to nearest 50)
    print("Generating synthetic option prices (Optimization: Vectorized implementation)...")
    
    S = df['close'].values
    sigma = df['sigma'].values
    
    # ATM Strike: Round to nearest 50
    K_ATM = np.round(S / 50) * 50
    K_OTM_CE = K_ATM + 100
    K_OTM_PE = K_ATM - 100
    
    # Applying Black Scholes
    # We can perform list comprehension or map, but numpy might be tricky with the complex formula
    # Let's use the pricer's method but adapted for arrays if possible, 
    # but our pricer uses standard math/norm which handles scalars. 
    # Let's just use apply or a simple loop for clarity in this focused file, 
    # or rewrite pricer for numpy arrays (best).
    
    # Rewriting BS for numpy arrays here for speed
    r = 0.07
    
    def bs_price_vec(option_type, S, K, T, sigma, r=0.07):
        d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        
        if option_type == 'CE':
            price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
        else:
            price = K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
        return price
        
    from scipy.stats import norm
    
    df['ce_atm_price'] = bs_price_vec('CE', S, K_ATM, T, sigma)
    df['pe_atm_price'] = bs_price_vec('PE', S, K_ATM, T, sigma)
    
    df['ce_otm_price'] = bs_price_vec('CE', S, K_OTM_CE, T, sigma)
    df['pe_otm_price'] = bs_price_vec('PE', S, K_OTM_PE, T, sigma) # OTM Put is Strike < Spot (Wait, OTM put is Strike < Spot. Yes. K_OTM_PE is K_ATM - 100. Correct.)
    
    print("Synthetic data generation complete.")
    return df

def process_daily_data():
    """Processes 10y Daily Data for Training."""
    nifty_path = os.path.join(DATA_DIR, "nifty_1d.parquet")
    vix_path = os.path.join(DATA_DIR, "indiavix_1d.parquet")
    
    if not os.path.exists(nifty_path): return None
    
    print("Loading 10y Daily Data...")
    nifty = pd.read_parquet(nifty_path)
    vix = pd.read_parquet(vix_path)
    
    # Merge
    nifty['date'] = nifty['datetime'].dt.date
    vix['date'] = vix['datetime'].dt.date
    vix_clean = vix[['date', 'close']].rename(columns={'close': 'vix_close'})
    
    merged = pd.merge(nifty, vix_clean, on='date', how='left')
    merged['vix_close'] = merged['vix_close'].ffill().bfill()
    merged['sigma'] = merged['vix_close'] / 100.0
    
    print("Adding indicators to Daily Data...")
    merged = add_indicators(merged)
    
    # SMART LABELING (Barrier Method)
    merged['target_close'] = merged['close'].shift(-1)
    merged['target_direction'] = (merged['target_close'] > merged['close'] * (1 + BARRIER_THRESHOLD)).astype(int)
    
    merged.dropna(inplace=True)
    
    return merged

def process_hourly_data():
    """Processes 2y Hourly Data for Training."""
    nifty_path = os.path.join(DATA_DIR, "nifty_1h.parquet")
    vix_path = os.path.join(DATA_DIR, "indiavix_1h.parquet")
    
    if not os.path.exists(nifty_path): return None
    
    print("Loading 2y Hourly Data...")
    nifty = pd.read_parquet(nifty_path)
    vix = pd.read_parquet(vix_path)
    
    # Merge VIX
    # VIX is fetched as 1h data too, so direct merge on datetime might work if timestamps align
    # But yfinance 1h timestamps might be slightly off between tickers.
    # Safest: Merge on 'date' + 'hour', or just ffill VIX.
    # Let's try simple datetime merge first, or ffill.
    
    nifty.sort_values('datetime', inplace=True)
    vix.sort_values('datetime', inplace=True)
    
    # Rename VIX
    vix_clean = vix[['datetime', 'close']].rename(columns={'close': 'vix_close'})
    
    # Merge using asof to match nearest timestamp (backward look)
    merged = pd.merge_asof(nifty, vix_clean, on='datetime', direction='backward')
    
    merged['vix_close'] = merged['vix_close'].ffill().bfill()
    merged['sigma'] = merged['vix_close'] / 100.0
    
    print("Adding indicators to Hourly Data...")
    merged = add_indicators(merged)
    
    # SMART LABELING (Barrier Method)
    merged['target_close'] = merged['close'].shift(-1)
    # Hourly is noisier, maybe higher threshold? Keeping 0.1% for consistency
    merged['target_direction'] = (merged['target_close'] > merged['close'] * (1 + BARRIER_THRESHOLD)).astype(int)
    
    merged.dropna(inplace=True)
    
    return merged

if __name__ == "__main__":
    # 1. Minute Data (Existing)
    # ... (Skipping 1m for now to focus on Hourly/Daily comparison if needed)
    
    # 2. Daily Data (New 10y)
    df_1d = process_daily_data()
    if df_1d is not None:
        df_1d_rich = generate_synthetic_options(df_1d)
        save_path_1d = os.path.join(DATA_DIR, "training_data_daily.parquet")
        df_1d_rich.to_parquet(save_path_1d, index=False)
        print(f"Daily Training Data (10y): {len(df_1d_rich)} rows saved.")

    # 3. Hourly Data (New 2y)
    df_1h = process_hourly_data()
    if df_1h is not None:
        df_1h_rich = generate_synthetic_options(df_1h)
        save_path_1h = os.path.join(DATA_DIR, "training_data_hourly.parquet")
        df_1h_rich.to_parquet(save_path_1h, index=False)
        print(f"Hourly Training Data (2y): {len(df_1h_rich)} rows saved.")

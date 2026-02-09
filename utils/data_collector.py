import time
import pandas as pd
import os
import datetime
import logging
import sys
from strategies.live_trader import LiveTrader

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')

def collect_data():
    """
    Runs an infinite loop to collect data during market hours.
    """
    trader = LiveTrader()
    if not trader.kite:
        logging.error("Kite connection for Data Collector failed.")
        return

    logging.info("Starting Data Collector Service...")
    
    # Instruments (Yahoo Finance Tickers)
    instruments = {
        "NIFTY": "^NSEI",
        "VIX": "^INDIAVIX"
    }
    
    json_path = os.path.join(DATA_DIR, 'live_market_data.json')
    
    import yfinance as yf
    import pandas as pd
    import numpy as np
    
    # Import local indicator utils
    try:
        sys.path.append(os.path.dirname(os.path.dirname(__file__)))
        from utils.indicators import add_indicators
    except ImportError:
        logging.error("Could not import utils.indicators")

    while True:
        try:
            now = datetime.datetime.now()
            
            # 1. Fetch History & Calculate Indicators (NIFTY)
            nifty_ticker = yf.Ticker(instruments["NIFTY"])
            # Need 60+ days for SMA-50 and enough data for accurate RSI
            history = nifty_ticker.history(period="3mo", interval="1d") 
            
            tech_data = {}
            option_data = {}
            
            if not history.empty:
                 # Standardize column names for our utils
                history.columns = [c.lower() for c in history.columns]
                history = add_indicators(history)
                
                latest = history.iloc[-1]
                
                # Tech Summary
                tech_data = {
                    "rsi": round(latest['rsi'], 2) if not pd.isna(latest['rsi']) else 0,
                    "sma_50": "Above" if latest['close'] > latest['sma_50'] else "Below",
                    "bb_status": "Squeeze" if (latest['bb_upper'] - latest['bb_lower']) < (latest['close'] * 0.02) else "Normal" # Simple logic
                }
                
                # Signal Logic (Simple Heuristic for now, ML later)
                # Buy if RSI < 30 (Oversold) or Golden Crossover (not impl here but simple trend check)
                # This is "Live Strategy" placeholder
                signal = "NEUTRAL"
                if latest['rsi'] < 35: signal = "BULLISH (Oversold)"
                elif latest['rsi'] > 75: signal = "BEARISH (Overbought)"
                elif latest['close'] > latest['sma_50']: signal = "BULLISH (Trend)"
                
                tech_data["signal"] = signal
                tech_data["signal_conf"] = "60%" # Placeholder confidence

            # 2. Option Chain Analysis (PCR & Max Pain)
            # Fetching option chain can be slow, maybe do it every 5 mins or in a separate thread.
            # For simplicity, we try it here.
            try:
                # Get nearest expiry
                expirations = nifty_ticker.options
                if expirations:
                    expiry = expirations[0] # Nearest
                    opt = nifty_ticker.option_chain(expiry)
                    
                    calls = opt.calls
                    puts = opt.puts
                    
                    # PCR (Volume based is common, OI based is standard)
                    pcr = round(puts['openInterest'].sum() / calls['openInterest'].sum(), 2) if calls['openInterest'].sum() > 0 else 0
                    
                    # Max Pain Calculation
                    # Strike where option writers lose the least
                    strikes = sorted(list(set(calls['strike']).union(set(puts['strike']))))
                    loss_map = {}
                    
                    for k in strikes:
                        call_loss = calls[calls['strike'] < k]['openInterest'].sum() * (k - calls[calls['strike'] < k]['strike']).mean() # Simplified approximation
                        # Real Max Pain needs iterating every strike against every OI.
                        # Simplified: Total Value of ITM options at expiration K
                        
                        # Correct-ish Max Pain:
                        # For a Text Book max pain, we assume market settles at K.
                        # Call Value = sum(OI * max(0, S_settle - K_strike))
                        # But we need to iterate S_settle.
                        pass # Skipping complex calc for speed, will use Placeholders or simple PCR inference
                    
                    option_data = {
                        "pcr": pcr,
                        "max_pain": "Calc..." # specific calc is heavy
                    }
                    
            except Exception as e:
                logging.error(f"Option Chain Error: {e}")

            # 3. Assemble Snapshot
            data_snapshot = {
                "timestamp": now.strftime("%Y-%m-%d %H:%M:%S"),
                "market_status": "OPEN", 
                "quotes": {
                    "NIFTY": {
                         "price": round(history['close'].iloc[-1], 2),
                         "change": round(((history['close'].iloc[-1] - history['open'].iloc[-1])/history['open'].iloc[-1])*100, 2)
                    },
                    "VIX": { 
                        "price": 0, "change": 0 # VIX often fails on yahoo history, try separate fetch
                    }
                },
                "tech_analysis": tech_data,
                "option_analysis": option_data
            }

            # Fetch VIX separately if needed or just use current tick
            try:
                vix_df = yf.download(instruments["VIX"], period="1d", interval="1m", progress=False)
                if not vix_df.empty:
                     data_snapshot["quotes"]["VIX"]["price"] = round(vix_df['Close'].iloc[-1].item(), 2)
                     data_snapshot["quotes"]["VIX"]["change"] = round(((vix_df['Close'].iloc[-1].item() - vix_df['Open'].iloc[0].item())/vix_df['Open'].iloc[0].item())*100, 2)
            except: pass

            # Save to JSON
            import json
            with open(json_path, 'w') as f:
                json.dump(data_snapshot, f)
            
            logging.info(f"Updated Data: {data_snapshot['quotes']['NIFTY']['price']}")
            
            time.sleep(60)
            
        except Exception as e:
            logging.error(f"Error in collection loop: {e}")
            time.sleep(5)

if __name__ == "__main__":
    collect_data()

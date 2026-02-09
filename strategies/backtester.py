import pandas as pd
import numpy as np
import yfinance as yf
import torch
import sys
import os
import logging

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from models.lstm_model import TradingLSTM
from utils.indicators import add_indicators
from strategies.dataset_generator import generate_synthetic_options

class Backtester:
    def __init__(self, symbol="^NSEI", period="730d", interval="1h", initial_capital=100000):
        self.symbol = symbol
        self.period = period
        self.interval = interval
        self.capital = initial_capital
        self.initial_capital = initial_capital
        self.portfolio = []
        self.trades = []
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load Model
        # Model is initialized in run() after data fetch ensures dimensions
        self.model = None

    def init_model(self, input_dim):
        try:
            model_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models', 'best_lstm_model.pth')
            if os.path.exists(model_path):
                # Initialize Model Structure
                self.model = TradingLSTM(input_dim=input_dim, hidden_dim=128, output_dim=1, num_layers=2).to(self.device)
                self.model.load_state_dict(torch.load(model_path, map_location=self.device, weights_only=True))
                self.model.eval()
                print(f"Model Loaded Successfully! Input Dim: {input_dim}")
            else:
                print("Model file not found.")
        except Exception as e:
            print(f"CRITICAL: Model load failed: {e}")
            self.model = None

    def fetch_data(self):
        logging.info(f"Fetching {self.period} data for {self.symbol}...")
        
        # 1. Fetch NIFTY
        # Use interval from init (now 1h default)
        df = yf.download(self.symbol, period=self.period, interval=self.interval, progress=False)
        if df.empty: return None
        if isinstance(df.columns, pd.MultiIndex): df.columns = df.columns.get_level_values(0)
        df.columns = [c.lower() for c in df.columns]
        
        # 2. Fetch VIX (Must match interval)
        vix = yf.download("^INDIAVIX", period=self.period, interval=self.interval, progress=False)
        if not vix.empty:
            if isinstance(vix.columns, pd.MultiIndex): vix.columns = vix.columns.get_level_values(0)
            vix.columns = [c.lower() for c in vix.columns]
            vix = vix[['close']].rename(columns={'close': 'vix_close'})
            
            # Merge
            df = df.join(vix)
            df['vix_close'] = df['vix_close'].ffill().bfill()
            df['sigma'] = df['vix_close'] / 100.0
        else:
            # Fallback if VIX fails
            df['vix_close'] = 15.0
            df['sigma'] = 0.15

        df = add_indicators(df)
        
        # Add Synthetic Options (Model Expects these columns)
        # Note: generate_synthetic_options prints to stdout, might clutter logs
        df = generate_synthetic_options(df)
        
        df.dropna(inplace=True)
        return df

    # ... (prepare_features remains)

    def normalize_data(self, df):
        # Create a copy for features
        norm_df = df.copy()
        exclude_cols = ['datetime', 'date', 'target_close', 'target_direction']
        feature_cols = [c for c in df.columns if c not in exclude_cols]
        
        # MinMax Scale (Global for the period)
        for col in feature_cols:
            min_val = df[col].min()
            max_val = df[col].max()
            if max_val - min_val > 1e-8:
                 norm_df[col] = (df[col] - min_val) / (max_val - min_val)
            else:
                 norm_df[col] = 0.0
        return norm_df

    def prepare_features(self, norm_df, idx, seq_len=30):
        # Explicit feature list to match train.py exactly
        allowed_features = [
            'close', 'high', 'low', 'open', 'volume', 
            'vix_close', 'sigma', 
            'rsi', 'macd', 'macd_signal', 
            'bb_upper', 'bb_mid', 'bb_lower', 
            'sma_50', 'sma_200', 'log_returns', 
            'ce_atm_price', 'pe_atm_price', 'ce_otm_price', 'pe_otm_price'
        ]
        
        # Ensure correct order
        feature_cols = [c for c in allowed_features if c in norm_df.columns]
        
        features = norm_df[feature_cols].values 
        
        if idx < seq_len - 1: return None
        seq = features[idx-seq_len+1 : idx+1]
        return torch.tensor(seq).float().unsqueeze(0).to(self.device)

    def run(self):
        df = self.fetch_data()
        if df is None: return {"error": "No Data Fetched"}
        
        # Prepare Normalized Data for AI
        norm_df = self.normalize_data(df)
        
        # Initialize Model with correct dimensions
        exclude_cols = ['datetime', 'date', 'target_close', 'target_direction']
        input_dim = len([c for c in norm_df.columns if c not in exclude_cols])
        
        print(f"DEBUG: Backtest Features ({input_dim}): {[c for c in norm_df.columns if c not in exclude_cols]}")
        
        self.init_model(input_dim)

        position = 0
        entry_price = 0
        seq_len = 30 
        
        target_pct = 0.05 
        stop_pct = 0.02   
        
        for i in range(seq_len, len(df)):
            row = df.iloc[i]     # RAW Price for Trading
            price = row['close']
            date = df.index[i]
            
            signal = 0
            
            # Check for Exit (TP/SL) if in position
            if position > 0:
                pnl_pct = (price - entry_price) / entry_price
                if pnl_pct >= target_pct: signal = -1 
                elif pnl_pct <= -stop_pct: signal = -1 
            
            # Predict Entry if no position
            if position == 0:
                # 1. AI PREDICTION
                if self.model:
                    try:
                        # PASS NORMALIZED DF to features
                        feat = self.prepare_features(norm_df, i, seq_len)
                        if feat is not None:
                            with torch.no_grad():
                                logits = self.model(feat)
                                pred = torch.sigmoid(logits).item()
                            
                            # Store for stats
                            if not hasattr(self, 'predictions'): self.predictions = []
                            self.predictions.append(pred)
                            
                            # Threshold raised to 0.65 because weighted model outputs are biased > 0.5
                            # Adjusted to 0.55 for shorter backtest periods (1yr has less data)
                            if pred > 0.55 and row['rsi'] < 45:
                                signal = 1 # BUY (Oversold + High Confidence AI)
                                
                    except Exception as e:
                        logging.error(f"Prediction Error: {e}")

            # Execute
            if position == 0 and signal == 1:
                qty = self.capital // price
                if qty > 0:
                    cost = qty * price
                    self.capital -= cost
                    position = qty
                    entry_price = price
                    self.trades.append({
                        "date": str(date.date()),
                        "type": "BUY",
                        "price": round(price, 2),
                        "qty": qty,
                        "pnl": 0,
                        "reason": "Hybrid"
                    })
            
            elif position > 0 and signal == -1:
                revenue = position * price
                pnl = revenue - (position * entry_price)
                self.capital += revenue
                
                self.trades.append({
                    "date": str(date.date()),
                    "type": "SELL",
                    "price": round(price, 2),
                    "qty": position,
                    "pnl": round(pnl, 2),
                    "reason": "TP" if (price > entry_price) else "SL"
                })
                position = 0
        
        # Metrics
        # ... (Metrics calculation same)
        total_sells = len([t for t in self.trades if t['type'] == 'SELL'])
        win_rate = (len([t for t in self.trades if t['type'] == 'SELL' and t['pnl'] > 0]) / total_sells) * 100 if total_sells > 0 else 0
        
        # Close final position for reporting purposes
        equity = self.capital
        if position > 0:
            final_price = df.iloc[-1]['close']
            position_value = position * final_price
            equity += position_value
            
            # Record the open trade as a 'virtual' sell
            self.trades.append({
                "date": str(df.index[-1].date()),
                "type": "HOLD",
                "price": round(final_price, 2),
                "qty": position,
                "pnl": round(position_value - (position * entry_price), 2),
                "reason": "End of Backtest"
            })

        total_return = ((equity - self.initial_capital) / self.initial_capital) * 100
        
        pred_stats = {}
        if hasattr(self, 'predictions') and self.predictions:
            pred_stats = {
                "min": min(self.predictions),
                "max": max(self.predictions),
                "avg": sum(self.predictions)/len(self.predictions)
            }
            print(f"DEBUG: AI Predictions Stats: {pred_stats}")
        
        return {
            "initial_capital": self.initial_capital,
            "final_capital": round(self.capital, 2),
            "total_return_pct": round(total_return, 2),
            "trades": self.trades,
            "win_rate": round(win_rate, 2),
            "total_trades": total_sells,
            "ai_stats": pred_stats
        }

if __name__ == "__main__":
    bt = Backtester()
    results = bt.run()
    print(results)

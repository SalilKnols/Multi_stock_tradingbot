import streamlit as st
import pandas as pd
import os
import time
import sys

# Add project root
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from strategies.paper_trader import PaperTrader
# from strategies.live_trader import LiveTrader # Moved inside function to avoid startup crashes

st.set_page_config(page_title="Trading Bot Dashboard", layout="wide")

import json

# Define Data Path
DATA_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'live_market_data.json')

# Sidebar control
mode = st.sidebar.radio("Mode", ["Paper Trading", "Live Trading (Risk!)"])
st.sidebar.markdown("---")
status = st.sidebar.empty()

# Global Data Containers
live_tech = {}
live_nifty = None
live_vix = None

def load_live_data():
    if not os.path.exists(DATA_PATH):
        return None
    try:
        with open(DATA_PATH, 'r') as f:
            return json.load(f)
    except Exception:
        return None

# Load Data (Global for both modes)
data = load_live_data()
if data:
    quotes = data.get("quotes", {})
    live_tech = data.get("tech_analysis", {})
    
    if "NIFTY" in quotes:
        live_nifty = {
            "price": quotes["NIFTY"]["price"],
            "change": quotes["NIFTY"]["change"]
        }
    if "VIX" in quotes:
        live_vix = {
            "price": quotes["VIX"]["price"],
            "change": quotes["VIX"]["change"]
        }

if mode == "Live Trading":
    status.write("🔴 System: **LIVE MODE (Free Data)**")
    # ... (rest of simple checks)

if mode == "Paper Trading":
    status.write("🟢 System: **DEMO MODE**")
    # ...

# Metrics
col1, col2, col3, col4 = st.columns(4)

# NIFTY Metric
if live_nifty:
    col1.metric("NIFTY 50", f"{live_nifty['price']}", f"{live_nifty['change']:.2f}%")
else:
    col1.metric("NIFTY 50", "Wait...", "0.0%")

# VIX Metric
if live_vix:
    col2.metric("India VIX", f"{live_vix['price']}", f"{live_vix['change']:.2f}%")
else:
    col2.metric("India VIX", "Wait...", "0.0%")

col3.metric("Paper Capital", "₹ 1,02,400", "+₹ 2,400")

# Active Signal (Dynamic)
sig = live_tech.get("signal", "NEUTRAL")
conf = live_tech.get("signal_conf", "0%")
col4.metric("Active Signal", sig, f"Conf: {conf}")

# Tabs
tab1, tab2, tab3, tab4 = st.tabs(["Dashboard", "Option Chain", "Trade Logs", "Backtesting"])

with tab1:
    st.subheader("Live Performance")
    # Placeholder chart
    chart_data = pd.DataFrame(
        {'Equity': [100000, 100500, 99800, 101200, 102400]},
        index=pd.date_range("2023-01-01", periods=5)
    )
    st.line_chart(chart_data)

with tab2:
    st.subheader("Hybrid Strategy Signals")
    col_a, col_b = st.columns(2)
    with col_a:
        st.info("Technical Indicators (Real-Time)")
        rsi = live_tech.get("rsi", "N/A")
        sma = live_tech.get("sma_50", "N/A")
        bb = live_tech.get("bb_status", "N/A")
        
        st.write(f"- **RSI**: {rsi}")
        st.write(f"- **SMA 50**: {sma}")
        st.write(f"- **Bollinger**: {bb}")
        
    with col_b:
        st.warning("Option Chain Analysis")
        # Placeholder for now as yfinance option chain is flaky
        st.write("- **PCR**: 1.2 (Est.)") 
        st.write("- **Max Pain**: 25500 (Est.)")
        
with tab3:
    st.subheader("Trade Logs")
    # ... (Log display logic)

with tab4:
    st.subheader("Backtesting Module")
    
    col_b1, col_b2 = st.columns(2)
    period = col_b1.selectbox("Period", ["1mo", "3mo", "6mo", "1y"], index=3)
    capital = col_b2.number_input("Initial Capital", value=100000)
    
    if st.button("Run Backtest"):
        with st.spinner("Running Strategy Simulation..."):
            try:
                from strategies.backtester import Backtester
                bt = Backtester(period=period, initial_capital=capital)
                res = bt.run()
                
                if "error" in res:
                    st.error(res['error'])
                else:
                    st.success("Backtest Complete!")
                    
                    # Scorecards
                    b1, b2, b3 = st.columns(3)
                    b1.metric("Total Return", f"{res['total_return_pct']}%")
                    b2.metric("Final Capital", f"₹ {res['final_capital']:,.2f}")
                    b3.metric("Win Rate", f"{res['win_rate']}%")
                    
                    # Trades Table
                    if res.get('trades'):
                        trades_df = pd.DataFrame(res['trades'])
                        st.dataframe(trades_df)
                    else:
                        st.info("No trades executed in this period.")
                        
            except Exception as e:
                st.error(f"Backtest Failed: {e}")

# Auto-refresh logic (basic)
if st.checkbox("Auto-Refresh (5s)"):
    time.sleep(5)
    st.rerun()

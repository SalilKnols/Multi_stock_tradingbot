# AI Options Trading Bot (NSE)

This project is an AI-powered trading bot designed for NSE Indices (NIFTY/BANKNIFTY) specifically optimized for the RTX 4060 GPU.

## Features
- **Hybrid Strategy**: Combines LSTM Deep Learning (PyTorch) with Technical Indicators (RSI, Bollinger Bands).
- **Option Simulation**: Trains on free Index data by simulating option prices (Black-Scholes).
- **Demo Mode**: Paper trading module to test strategies without real capital.
- **Live Dashboard**: Streamlit interface for monitoring trade signals and P&L.
- **Data Collector**: Continuous tick logger for building high-quality datasets.

## Setup

1. **Install Dependencies**
   (Already done via `requirements.txt`)
   ```bash
   pip install -r requirements.txt
   ```

2. **Fetch Data**
   Download 5 years of Index Data and VIX Data:
   ```bash
   ./run.sh utils/data_loader.py
   ./run.sh utils/vix_loader.py
   ```

3. **Generate Training Dataset**
   Merge Index + VIX and generate synthetic option prices:
   ```bash
   ./run.sh strategies/dataset_generator.py
   ```

4. **Train Model**
   Train the LSTM on your GPU:
   ```bash
   ./run.sh models/train.py
   ```

    **Aggressive Optimization (Optional)**
    To train for longer epochs (e.g. 1000) on Hourly data:
    ```bash
    ./run.sh models/train_optimized.py --epochs 1000
    ```

## Running the Bot

### Dashboard & Control Panel
Start the Streamlit UI to view signals and control the bot:
```bash
streamlit run dashboard/app.py
```


### Modes
- **Paper Trading**: Default mode. Simulates orders.
- **Live Trading**: Requires `.env` file with Zerodha Kite credentials.

## Configuration
Create a `.env` file in the root directory for Live Trading:
```
KITE_API_KEY=your_api_key
KITE_API_SECRET=your_api_secret
KITE_ACCESS_TOKEN=your_access_token
```

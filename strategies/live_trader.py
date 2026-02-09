from kiteconnect import KiteConnect
import os
import logging
from dotenv import load_dotenv

# Load env variables (API Keys)
load_dotenv()

class LiveTrader:
    def __init__(self):
        self.api_key = os.getenv("KITE_API_KEY")
        self.api_secret = os.getenv("KITE_API_SECRET")
        self.access_token = os.getenv("KITE_ACCESS_TOKEN")
        
        if not self.api_key or not self.access_token:
            logging.warning("Kite API credentials not found in env. Live Trading will fail.")
            self.kite = None
        else:
            try:
                self.kite = KiteConnect(api_key=self.api_key)
                self.kite.set_access_token(self.access_token)
                logging.info("Connected to Kite API")
            except Exception as e:
                logging.error(f"Failed to connect to Kite: {e}")
                self.kite = None

    def place_order(self, symbol, transaction_type, qty, product='MIS', variety='regular'):
        """
        Places a live order.
        transaction_type: 'BUY' or 'SELL'
        """
        if not self.kite:
            print("Live Trader not initialized.")
            return None
            
        try:
            order_id = self.kite.place_order(
                tradingsymbol=symbol,
                exchange=self.kite.EXCHANGE_NFO,
                transaction_type=self.kite.TRANSACTION_TYPE_BUY if transaction_type == 'BUY' else self.kite.TRANSACTION_TYPE_SELL,
                quantity=qty,
                variety=self.kite.VARIETY_REGULAR,
                order_type=self.kite.ORDER_TYPE_MARKET,
                product=self.kite.PRODUCT_MIS,
                validity=self.kite.VALIDITY_DAY
            )
            print(f"Order placed. ID: {order_id}")
            return order_id
        except Exception as e:
            print(f"Order placement failed: {e}")
            return None

    def get_positions(self):
        if not self.kite:
            return {}
        try:
            return self.kite.positions()
        except Exception:
            return {}

    def get_quote(self, symbol):
        """Fetches live quote for a symbol."""
        if not self.kite:
            return None
        try:
            # Symbol format for Kite usually "NSE:NIFTY 50" or similar.
            # For indices, it might be "NSE:NIFTY 50"
            quotes = self.kite.quote(symbol)
            return quotes.get(symbol)
        except Exception as e:
            logging.error(f"Error fetching quote for {symbol}: {e}")
            return None

if __name__ == "__main__":
    # Test connection
    trader = LiveTrader()
    if trader.kite:
        print("Live Trader Ready.")
    else:
        print("Live Trader Config Missing.")

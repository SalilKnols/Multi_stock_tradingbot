import pandas as pd
import datetime
import os

LOG_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'logs')

class PaperTrader:
    def __init__(self, initial_capital=100000):
        self.capital = initial_capital
        self.positions = {} # {symbol: {'qty': 0, 'avg_price': 0}}
        self.orders = []
        self.pnl_history = []
        
        # Ensure log dir exists
        os.makedirs(LOG_DIR, exist_ok=True)
        self.trade_log_path = os.path.join(LOG_DIR, 'paper_trades.csv')
        
    def place_order(self, symbol, transaction_type, qty, price, tag="Algo"):
        """
        Simulates placing an order.
        transaction_type: 'BUY' or 'SELL'
        """
        timestamp = datetime.datetime.now()
        value = qty * price
        
        if transaction_type == 'BUY':
            if value > self.capital:
                print(f"Insufficient funds: Have {self.capital}, Need {value}")
                return False
                
            self.capital -= value
            
            # Update Position
            if symbol not in self.positions:
                self.positions[symbol] = {'qty': 0, 'bias': 'LONG'}
            
            # Simple avg price calculation if adding to position
            # (Not handling complex FIFO/LIFO for paper trade, just Weighted Avg)
            curr_qty = self.positions[symbol]['qty']
            curr_avg = self.positions[symbol].get('avg_price', 0)
            
            new_qty = curr_qty + qty
            new_avg = ((curr_qty * curr_avg) + (qty * price)) / new_qty
            
            self.positions[symbol]['qty'] = new_qty
            self.positions[symbol]['avg_price'] = new_avg
            
            print(f"PAPER BUY: {qty} {symbol} @ {price}")

        elif transaction_type == 'SELL':
            if symbol not in self.positions or self.positions[symbol]['qty'] < qty:
                print(f"Invalid SELL: Not enough quantity to sell.")
                return False
                
            self.capital += value
            
            # Calculate Realized PnL on this chunk
            avg_buy_price = self.positions[symbol]['avg_price']
            pnl = (price - avg_buy_price) * qty
            self.pnl_history.append({'timestamp': timestamp, 'pnl': pnl})
            
            self.positions[symbol]['qty'] -= qty
            
            print(f"PAPER SELL: {qty} {symbol} @ {price} | PnL: {pnl:.2f}")

        # Log Order
        order = {
            'timestamp': timestamp,
            'symbol': symbol,
            'type': transaction_type,
            'qty': qty,
            'price': price,
            'tag': tag
        }
        self.orders.append(order)
        self._save_logs()
        return True

    def get_portfolio_value(self, current_prices):
        """
        Calculate total equity (Capital + Unrealized PnL).
        current_prices: dict {symbol: price}
        """
        equity = self.capital
        for sym, pos in self.positions.items():
            qty = pos['qty']
            if qty > 0 and sym in current_prices:
                equity += qty * current_prices[sym]
        return equity

    def _save_logs(self):
        df = pd.DataFrame(self.orders)
        df.to_csv(self.trade_log_path, index=False)

if __name__ == "__main__":
    pt = PaperTrader()
    pt.place_order("NIFTY23JAN18000CE", "BUY", 50, 100)
    pt.place_order("NIFTY23JAN18000CE", "SELL", 50, 120)
    print(f"Final Capital: {pt.capital}")

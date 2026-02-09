"""
Stock Universe Configuration for Multi-Stock Scanner

Defines the Top 20 most liquid NSE F&O stocks for scanning.
These stocks represent ~70% of daily F&O volume and provide
excellent liquidity (tight spreads, minimal slippage).
"""

# Top 20 Liquid NSE F&O Stocks
STOCK_UNIVERSE = [
    # Indices (High Volume)
    "^NSEI",        # NIFTY 50
    "^NSEBANK",     # BANKNIFTY
    
    # Banking/Finance (High Liquidity)
    "HDFCBANK.NS",
    "ICICIBANK.NS",
    "KOTAKBANK.NS",
    "AXISBANK.NS",
    "SBIN.NS",
    "BAJFINANCE.NS",
    
    # IT (High Volume)
    "TCS.NS",
    "INFY.NS",
    "WIPRO.NS",
    "HCLTECH.NS",
    
    # Auto
    "MARUTI.NS",
    "TATAMOTORS.BO",  # Use BSE ticker (.BO) instead of NSE
    "M&M.NS",
    
    # Conglomerate/Industrial
    "RELIANCE.NS",
    "LT.NS",
    "TATASTEEL.NS",
    
    # FMCG/Telecom
    "ITC.NS",
    "BHARTIARTL.NS"
]

# Sector Mapping for Diversification
SECTOR_MAP = {
    "INDEX": ["^NSEI", "^NSEBANK"],
    "BANKING": ["HDFCBANK.NS", "ICICIBANK.NS", "KOTAKBANK.NS", "AXISBANK.NS", "SBIN.NS"],
    "FINANCE": ["BAJFINANCE.NS"],
    "IT": ["TCS.NS", "INFY.NS", "WIPRO.NS", "HCLTECH.NS"],
    "AUTO": ["MARUTI.NS", "TATAMOTORS.NS", "M&M.NS"],
    "CONGLOMERATE": ["RELIANCE.NS"],
    "INDUSTRIAL": ["LT.NS", "TATASTEEL.NS"],
    "FMCG": ["ITC.NS"],
    "TELECOM": ["BHARTIARTL.NS"]
}

# Reverse mapping: Stock -> Sector
STOCK_TO_SECTOR = {}
for sector, stocks in SECTOR_MAP.items():
    for stock in stocks:
        STOCK_TO_SECTOR[stock] = sector


def get_stock_sector(symbol):
    """Get sector for a given stock symbol."""
    return STOCK_TO_SECTOR.get(symbol, "UNKNOWN")


def get_active_stocks():
    """
    Returns list of active stocks to scan.
    Can be filtered dynamically based on market conditions.
    """
    return STOCK_UNIVERSE


def validate_diversification(selected_stocks):
    """
    Validates that selected stocks are diversified across sectors.
    
    Rules:
    - Max 1 stock per sector (except INDEX)
    - Prefer non-correlated sectors
    
    Returns: bool, error_message
    """
    sectors_used = set()
    
    for stock in selected_stocks:
        sector = get_stock_sector(stock)
        
        # Allow multiple INDEX positions
        if sector == "INDEX":
            continue
            
        if sector in sectors_used:
            return False, f"Multiple stocks from {sector} sector: {stock}"
        
        sectors_used.add(sector)
    
    return True, "Diversification validated"


if __name__ == "__main__":
    print(f"Stock Universe: {len(STOCK_UNIVERSE)} stocks")
    print(f"Sectors: {list(SECTOR_MAP.keys())}")
    
    # Test diversification
    test_portfolio = ["^NSEI", "HDFCBANK.NS", "TCS.NS", "RELIANCE.NS"]
    valid, msg = validate_diversification(test_portfolio)
    print(f"\nTest Portfolio: {test_portfolio}")
    print(f"Valid: {valid}, Message: {msg}")

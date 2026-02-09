import numpy as np
from scipy.stats import norm

class BlackScholesPricer:
    def __init__(self, risk_free_rate=0.07):
        """
        Initialize the pricer.
        risk_free_rate: Annual risk-free interest rate (default 7% for India).
        """
        self.r = risk_free_rate

    def d1(self, S, K, T, sigma):
        """
        Calculate d1 parameter.
        S: Spot Price
        K: Strike Price
        T: Time to Expiry (in years)
        sigma: Volatility (annualized)
        """
        # Avoid division by zero
        if T <= 0 or sigma <= 0:
            return 0
        return (np.log(S / K) + (self.r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))

    def d2(self, d1, T, sigma):
        if T <= 0 or sigma <= 0:
            return 0
        return d1 - sigma * np.sqrt(T)

    def price(self, option_type, S, K, T, sigma):
        """
        Calculate Option Price.
        option_type: 'CE' (Call) or 'PE' (Put)
        S: Spot Price
        K: Strike Price
        T: Time to Expiry (in years)
        sigma: Volatility (decimal, e.g., 0.15 for 15%)
        """
        if T <= 0:
            return max(0, S - K) if option_type == 'CE' else max(0, K - S)

        d1_val = self.d1(S, K, T, sigma)
        d2_val = self.d2(d1_val, T, sigma)

        if option_type == 'CE':
            price = S * norm.cdf(d1_val) - K * np.exp(-self.r * T) * norm.cdf(d2_val)
        else:
            price = K * np.exp(-self.r * T) * norm.cdf(-d2_val) - S * norm.cdf(-d1_val)

        return max(price, 0.05) # Minimum tick size usually 0.05

    def get_greeks(self, option_type, S, K, T, sigma):
        """
        Calculate Delta, Gamma, Theta, Vega.
        """
        if T <= 0:
            return {'delta': 0, 'gamma': 0, 'theta': 0, 'vega': 0}

        d1_val = self.d1(S, K, T, sigma)
        d2_val = self.d2(d1_val, T, sigma)
        
        pdf_d1 = norm.pdf(d1_val)
        cdf_d1 = norm.cdf(d1_val)
        cdf_neg_d1 = norm.cdf(-d1_val)
        
        # Gamma and Vega are same for Call and Put
        gamma = pdf_d1 / (S * sigma * np.sqrt(T))
        vega = S * pdf_d1 * np.sqrt(T) / 100 # VIX is usually usually quoted in percentage points

        if option_type == 'CE':
            delta = cdf_d1
            theta = (- (S * pdf_d1 * sigma) / (2 * np.sqrt(T)) - self.r * K * np.exp(-self.r * T) * norm.cdf(d2_val))
        else:
            delta = cdf_neg_d1 - 1
            theta = (- (S * pdf_d1 * sigma) / (2 * np.sqrt(T)) + self.r * K * np.exp(-self.r * T) * norm.cdf(-d2_val))

        # Theta is usually per day
        theta = theta / 365.0 

        return {
            'delta': delta,
            'gamma': gamma,
            'theta': theta,
            'vega': vega
        }

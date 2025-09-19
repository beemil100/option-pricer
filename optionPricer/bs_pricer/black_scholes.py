import math
from typing import Tuple, Literal
from scipy.stats import norm

def d1_d2(S: float, K: float, r: float, q: float, sigma: float, T: float) -> Tuple[float, float]:
    if sigma <= 0 or T <= 0 or S <= 0 or K <= 0:
        raise ValueError("Inputs must be positive and sigma,T>0.")
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    return d1, d2

def call_price(S: float, K: float, r: float, q: float, sigma: float, T: float) -> float:
    d1, d2 = d1_d2(S, K, r, q, sigma, T)
    return S * math.exp(-q*T) * norm.cdf(d1) - K * math.exp(-r*T) * norm.cdf(d2)

def put_price(S: float, K: float, r: float, q: float, sigma: float, T: float) -> float:
    d1, d2 = d1_d2(S, K, r, q, sigma, T)
    return K * math.exp(-r*T) * norm.cdf(-d2) - S * math.exp(-q*T) * norm.cdf(-d1)

def greeks(option: Literal["call","put"], S: float, K: float, r: float, q: float, sigma: float, T: float):
    d1, d2 = d1_d2(S, K, r, q, sigma, T)
    Nd1 = norm.cdf(d1)
    Nmd1 = norm.cdf(-d1)
    pdf_d1 = norm.pdf(d1)
    disc_r = math.exp(-r*T)
    disc_q = math.exp(-q*T)

    delta_call = disc_q * Nd1
    delta_put = -disc_q * Nmd1
    gamma = disc_q * pdf_d1 / (S * sigma * math.sqrt(T))
    vega = S * disc_q * pdf_d1 * math.sqrt(T)  # per 1.0 vol
    theta_call = (-S * disc_q * pdf_d1 * sigma / (2 * math.sqrt(T))
                  - r * K * disc_r * norm.cdf(d2)
                  + q * S * disc_q * norm.cdf(d1))
    theta_put = (-S * disc_q * pdf_d1 * sigma / (2 * math.sqrt(T))
                 + r * K * disc_r * norm.cdf(-d2)
                 - q * S * disc_q * norm.cdf(-d1))
    rho_call = K * T * disc_r * norm.cdf(d2)
    rho_put = -K * T * disc_r * norm.cdf(-d2)

    if option == "call":
        return {"delta": delta_call, "gamma": gamma, "vega": vega, "theta": theta_call, "rho": rho_call}
    elif option == "put":
        return {"delta": delta_put, "gamma": gamma, "vega": vega, "theta": theta_put, "rho": rho_put}
    else:
        raise ValueError("option must be 'call' or 'put'")

from typing import Literal
from .black_scholes import call_price, put_price

def implied_volatility(option: Literal["call","put"],
                       S: float, K: float, r: float, q: float, T: float,
                       market_price: float,
                       tol: float = 1e-8,
                       max_iter: int = 100,
                       initial_sigma: float = 0.2) -> float:
    if market_price <= 0:
        raise ValueError("market_price must be > 0")
    sigma = max(initial_sigma, 1e-6)
    for _ in range(max_iter):
        price = call_price(S,K,r,q,sigma,T) if option == "call" else put_price(S,K,r,q,sigma,T)
        # Numerical vega
        eps = 1e-5
        price_up = call_price(S,K,r,q,sigma+eps,T) if option == "call" else put_price(S,K,r,q,sigma+eps,T)
        price_dn = call_price(S,K,r,q,sigma-eps,T) if option == "call" else put_price(S,K,r,q,sigma-eps,T)
        vega = (price_up - price_dn) / (2*eps)
        diff = price - market_price
        if abs(diff) < tol:
            return max(sigma, 0.0)
        if vega < 1e-12:
            break
        sigma = max(sigma - diff/vega, 1e-8)
    # Fallback to bisection
    lo, hi = 1e-6, 5.0
    for _ in range(200):
        mid = 0.5*(lo+hi)
        mid_price = call_price(S,K,r,q,mid,T) if option == "call" else put_price(S,K,r,q,mid,T)
        if mid_price > market_price:
            hi = mid
        else:
            lo = mid
    return 0.5*(lo+hi)

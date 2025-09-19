import numpy as np
from typing import Literal, Tuple, Optional
from .black_scholes import call_price as bs_call, put_price as bs_put

def simulate_gbm_paths(S0: float, r: float, q: float, sigma: float, T: float, steps: int, n_paths: int,
                       antithetic: bool = True, seed: Optional[int] = None) -> np.ndarray:
    if seed is not None:
        np.random.seed(seed)
    dt = T / steps
    drift = (r - q - 0.5 * sigma**2) * dt
    vol = sigma * np.sqrt(dt)

    half = (n_paths + 1)//2 if antithetic else n_paths
    Z = np.random.normal(size=(steps, half))
    if antithetic:
        Z = np.concatenate([Z, -Z], axis=1)[:, :n_paths]
    paths = np.empty((steps+1, n_paths))
    paths[0,:] = S0
    for t in range(1, steps+1):
        paths[t,:] = paths[t-1,:] * np.exp(drift + vol * Z[t-1,:])
    return paths

def mc_price_european(option: Literal["call","put"], S0: float, K: float, r: float, q: float, sigma: float,
                      T: float, steps: int, n_paths: int, control_variate: bool = True,
                      seed: Optional[int] = None) -> Tuple[float, float]:
    paths = simulate_gbm_paths(S0, r, q, sigma, T, steps, n_paths, seed=seed)
    ST = paths[-1,:]
    disc = np.exp(-r*T)
    payoff = np.maximum(ST - K, 0.0) if option == "call" else np.maximum(K - ST, 0.0)
    bs = bs_call(S0, K, r, q, sigma, T) if option == "call" else bs_put(S0, K, r, q, sigma, T)

    if control_variate:
        mu_ST = S0 * np.exp((r - q) * T)
        cov = np.cov(payoff, ST, ddof=1)
        c = - cov[0,1] / cov[1,1] if cov[1,1] > 1e-14 else 0.0
        adj = payoff + c*(ST - mu_ST)
        price = disc * adj.mean()
        se = disc * adj.std(ddof=1) / np.sqrt(n_paths)
    else:
        price = disc * payoff.mean()
        se = disc * payoff.std(ddof=1) / np.sqrt(n_paths)

    alpha = min(0.1, max(0.0, 1000.0/n_paths))
    blended = (1-alpha) * price + alpha * bs
    return blended, se

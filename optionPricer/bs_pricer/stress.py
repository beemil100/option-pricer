from typing import Iterable, Dict, Literal
import pandas as pd
from .black_scholes import call_price, put_price, greeks

def apply_shock(S: float, r: float, q: float, sigma: float, shocks: Dict[str, float]):
    S1 = S * (1.0 + shocks.get("dS_rel", 0.0)) + shocks.get("dS_abs", 0.0)
    r1 = r + shocks.get("dr", 0.0)
    q1 = q + shocks.get("dq", 0.0)
    vol1 = sigma * (1.0 + shocks.get("dvol_rel", 0.0)) + shocks.get("dvol_abs", 0.0)
    vol1 = max(vol1, 1e-8)
    return S1, r1, q1, vol1

def run_stress_grid(option: Literal["call","put"], S: float, K: float, r: float, q: float, sigma: float, T: float,
                    dS_rel: Iterable[float] = (-0.2, -0.1, 0.0, 0.1, 0.2),
                    dvol_rel: Iterable[float] = (-0.5, -0.25, 0.0, 0.25, 0.5)):
    rows = []
    for ds in dS_rel:
        for dv in dvol_rel:
            S1, r1, q1, vol1 = apply_shock(S, r, q, sigma, {"dS_rel": ds, "dvol_rel": dv})
            price = call_price(S1,K,r1,q1,vol1,T) if option == "call" else put_price(S1,K,r1,q1,vol1,T)
            g = greeks(option,S1,K,r1,q1,vol1,T)
            rows.append({"dS_rel": ds, "dvol_rel": dv, "S": S1, "sigma": vol1, "price": price, **g})
    df = pd.DataFrame(rows).sort_values(["dS_rel","dvol_rel"]).reset_index(drop=True)
    return df

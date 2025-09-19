import numpy as np
from typing import Tuple

def var_cvar_from_pnl(pnl: np.ndarray, alpha: float = 0.95) -> Tuple[float, float]:
    if pnl.size == 0:
        raise ValueError("pnl array empty")
    pnl_sorted = np.sort(pnl)
    idx = int((1-alpha) * len(pnl_sorted))
    var = pnl_sorted[idx]
    cvar = pnl_sorted[:idx+1].mean()
    return var, cvar

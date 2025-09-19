import sys
from pathlib import Path

# Make sure we can import the local package when running via Streamlit
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from bs_pricer import (
    call_price, put_price, greeks,
    simulate_gbm_paths, mc_price_european,
    run_stress_grid, implied_volatility
)

st.set_page_config(page_title="Option Pricer (BS + Monte Carlo)", layout="wide")
st.caption("A personal project by Eemil Ylä-Nikkilä")

# ------------- Sidebar controls -------------
st.sidebar.header("Parameters")

opt_type = st.sidebar.selectbox("Option type", ["call", "put"], index=0)

col1, col2 = st.sidebar.columns(2)
S    = col1.number_input("Spot (S)", min_value=0.01, value=100.0, step=1.0)
K    = col2.number_input("Strike (K)", min_value=0.01, value=100.0, step=1.0)

col3, col4 = st.sidebar.columns(2)
r    = col3.number_input("Risk-free rate (r)", value=0.02, step=0.01, format="%.4f")
q    = col4.number_input("Dividend yield (q)", value=0.00, step=0.01, format="%.4f")

col5, col6 = st.sidebar.columns(2)
sigma = col5.number_input("Volatility (σ)", min_value=0.0001, value=0.20, step=0.01, format="%.4f")
T     = col6.number_input("Maturity (years, T)", min_value=0.0001, value=1.0, step=0.1, format="%.4f")

st.sidebar.markdown("---")
st.sidebar.subheader("Monte Carlo")
mc_on   = st.sidebar.checkbox("Run Monte Carlo", value=True)
n_paths = st.sidebar.number_input("Paths", min_value=1000, max_value=500000, value=20000, step=1000)
steps   = st.sidebar.number_input("Steps", min_value=10, max_value=2000, value=252, step=10)
seed    = st.sidebar.number_input("Seed (optional, 0 = random)", min_value=0, value=7, step=1)

st.sidebar.markdown("---")
st.sidebar.subheader("Stress grid")
stress_on = st.sidebar.checkbox("Run stress grid", value=True)
dS_vals   = st.sidebar.multiselect("dS_rel values", [-0.2, -0.1, 0.0, 0.1, 0.2], default=[-0.2, 0.0, 0.2])
dvol_vals = st.sidebar.multiselect("dvol_rel values", [-0.5, -0.25, 0.0, 0.25, 0.5], default=[-0.5, 0.0, 0.5])

st.sidebar.markdown("---")
st.sidebar.caption("Tip: Toggle MC or Stress to speed up.")

# ------------- Core calculations -------------
# Black–Scholes price
if opt_type == "call":
    bs_price = call_price(S, K, r, q, sigma, T)
else:
    bs_price = put_price(S, K, r, q, sigma, T)

g = greeks(opt_type, S, K, r, q, sigma, T)

# ------------- Layout -------------
st.title("Black–Scholes Option Pricer + Monte Carlo Stress Testing")

top_left, top_right = st.columns([1,1])

with top_left:
    st.subheader("Black–Scholes (closed-form)")
    st.metric("Price", f"{bs_price:,.6f}")
    st.write(pd.DataFrame(
        {"Greek": ["Delta","Gamma","Vega","Theta","Rho"],
         "Value": [g["delta"], g["gamma"], g["vega"], g["theta"], g["rho"]]}
    ))

with top_right:
    st.subheader("Implied Volatility (sanity check)")
    try:
        iv = implied_volatility(opt_type, S, K, r, q, T, market_price=bs_price)
        st.write(f"Implied vol from BS price: **{iv:.4f}** (should be close to σ = {sigma:.4f})")
    except Exception as e:
        st.warning(f"IV solve skipped: {e}")

# ------------- Monte Carlo -------------
if mc_on:
    st.markdown("---")
    st.subheader("Monte Carlo Pricing")

    mc_price, mc_se = mc_price_european(opt_type, S, K, r, q, sigma, T,
                                        steps=int(steps), n_paths=int(n_paths),
                                        seed=(None if seed == 0 else int(seed)))
    st.write(f"MC {opt_type} price: **{mc_price:.6f}** ± {1.96*mc_se:.6f} (95% CI)")
    # Plot terminal distribution and payoff distribution
    paths = simulate_gbm_paths(S, r, q, sigma, T, steps=int(steps), n_paths=int(min(n_paths, 40000)),
                               seed=(None if seed == 0 else int(seed)))
    ST = paths[-1, :]
    disc = np.exp(-r * T)
    payoff = np.maximum(ST - K, 0.0) if opt_type == "call" else np.maximum(K - ST, 0.0)

    # Terminal distribution
    fig1, ax1 = plt.subplots()
    ax1.hist(ST, bins=60, density=True)
    ax1.set_title("Terminal Price Distribution (GBM)")
    ax1.set_xlabel("S_T"); ax1.set_ylabel("Density")
    st.pyplot(fig1)

    # Discounted payoff distribution
    fig2, ax2 = plt.subplots()
    ax2.hist(disc * payoff, bins=60, density=True)
    ax2.set_title("Discounted Payoff Distribution")
    ax2.set_xlabel("Discounted Payoff"); ax2.set_ylabel("Density")
    st.pyplot(fig2)

# ------------- Stress Grid -------------
if stress_on:
    st.markdown("---")
    st.subheader("Stress Grid (Spot & Vol shocks)")
    df = run_stress_grid(opt_type, S, K, r, q, sigma, T,
                         dS_rel=tuple(sorted(set(dS_vals))),
                         dvol_rel=tuple(sorted(set(dvol_vals))))
    st.dataframe(df, use_container_width=True)

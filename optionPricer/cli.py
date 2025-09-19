#!/usr/bin/env python3
import argparse
from bs_pricer.black_scholes import call_price, put_price, greeks
from bs_pricer.monte_carlo import mc_price_european
from bs_pricer.stress import run_stress_grid

def main():
    p = argparse.ArgumentParser(description="Black-Scholes pricer + Monte Carlo stress testing")
    p.add_argument("--option", choices=["call","put"], default="call")
    p.add_argument("--S", type=float, required=True)
    p.add_argument("--K", type=float, required=True)
    p.add_argument("--r", type=float, default=0.01)
    p.add_argument("--q", type=float, default=0.0)
    p.add_argument("--sigma", type=float, required=True)
    p.add_argument("--T", type=float, required=True)
    p.add_argument("--mc", action="store_true", help="Use Monte Carlo as well")
    p.add_argument("--n_paths", type=int, default=100000)
    p.add_argument("--steps", type=int, default=252)
    p.add_argument("--stress", action="store_true", help="Run stress grid")
    args = p.parse_args()

    if args.option == "call":
        price = call_price(args.S,args.K,args.r,args.q,args.sigma,args.T)
    else:
        price = put_price(args.S,args.K,args.r,args.q,args.sigma,args.T)
    g = greeks(args.option,args.S,args.K,args.r,args.q,args.sigma,args.T)
    print(f"BS {args.option} price: {price:.6f}")
    for k,v in g.items():
        print(f"{k}: {v:.6f}")

    if args.mc:
        mc, se = mc_price_european(args.option,args.S,args.K,args.r,args.q,args.sigma,args.T,args.steps,args.n_paths)
        print(f"MC {args.option} price: {mc:.6f} ± {1.96*se:.6f} (95% CI)")

    if args.stress:
        df = run_stress_grid(args.option,args.S,args.K,args.r,args.q,args.sigma,args.T)
        print(df.to_string(index=False))

if __name__ == "__main__":
    main()

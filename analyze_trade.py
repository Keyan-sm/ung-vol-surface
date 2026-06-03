#!/usr/bin/env python
"""Read one contract off the fitted surface: SVI model IV vs the market.

A worked example of using the surface to see where a single quote sits relative to the
model. It reports the gap between the model's IV and the market's, nothing more. This is a
read on where the market and the model disagree, not a trade recommendation.

Usage:
    python analyze_trade.py --ticker UNG --strike 19 --dte 17
"""
import argparse
import sys

sys.path.insert(0, "src")

from vol_surface import calibrate_full_surface, get_option_chain, interpolate_surface


def main() -> None:
    parser = argparse.ArgumentParser(description="SVI model IV vs market IV for one contract.")
    parser.add_argument("--ticker", default="UNG")
    parser.add_argument("--strike", type=float, required=True)
    parser.add_argument("--dte", type=int, required=True, help="days to expiry")
    args = parser.parse_args()

    df, spot, _ = get_option_chain(ticker=args.ticker)
    surface_params, _ = calibrate_full_surface(df, min_volume=0, min_oi=0, max_last_trade_age_days=None)

    model_iv = interpolate_surface(args.strike, args.dte / 365.0, spot, surface_params)
    print(f"{args.ticker}  spot=${spot:.2f}  strike={args.strike}  DTE={args.dte}")
    print(f"SVI model IV: {model_iv * 100:.1f}%")
    print("Compare this to the contract's market mid IV to see how far the quote sits from")
    print("the fitted surface. A large gap means the market and the model disagree there.")


if __name__ == "__main__":
    main()

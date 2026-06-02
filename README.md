# ung-vol-surface

**Builds and fits an arbitrage-constrained implied-volatility surface for UNG (United
States Natural Gas Fund) options, then flags contracts that look mispriced relative to
the fitted surface.** Pulls live option chains from Yahoo Finance, computes IV from
executable bid/ask mids, calibrates the **SVI** parameterization per expiry under
no-arbitrage constraints, and renders interactive Plotly charts.

```bash
python src/ung_vol_surface.py --ticker UNG
```

## What it does

1. **Ingests** the full UNG option chain from Yahoo Finance (`yfinance`). Falls back to
   built-in sample data if the API is unavailable, and can load a CSV instead.
2. **Computes implied vol** from the **bid/ask mid** (an executable price) by inverting
   Black–Scholes with a bisection solver — not the often-stale `lastPrice` or vendor IV.
   Vendor IV is used only as a sanity-checked fallback.
3. **Calibrates SVI** per expiry slice:
   `w(k) = a + b·[ρ(k−m) + √((k−m)² + σ²)]`, total variance vs log-moneyness `k`.
   Fit by volume-weighted least squares with a **global** search
   (`differential_evolution`) refined by a **local** optimizer (SLSQP).
4. **Enforces no-arbitrage** on every slice: `b ≥ 0`, `|ρ| < 1`, `σ > 0`, and
   `a + b·σ·√(1−ρ²) ≥ 0` (so total variance stays non-negative for all strikes).
5. **Assembles the surface** by interpolating across expiries in **total-variance space**.
6. **Detects mispricings**: flags contracts whose market IV deviates from the fitted
   model IV by more than `max(threshold, bid–ask width in IV)` — i.e. beyond execution
   cost — and ranks the rich/cheap candidates with liquidity metrics.

## Why SVI

SVI fits each volatility smile with five interpretable parameters and, under the
constraints above, is free of static (butterfly) arbitrage. That makes it a standard,
defensible way to turn a noisy set of quoted option prices into a smooth, queryable
surface.

## Install

```bash
git clone https://github.com/Keyan-sm/ung-vol-surface.git
cd ung-vol-surface
pip install -r requirements.txt
```

## Usage

**Command line** (live data; best during US market hours):

```bash
python src/ung_vol_surface.py --ticker UNG          # any ticker, e.g. USO
python src/ung_vol_surface.py --min-volume 10 --min-oi 50 --max-trade-age 1
```

| Flag | Meaning | Default |
| --- | --- | --- |
| `--ticker` | Ticker symbol | `UNG` |
| `--min-volume` | Minimum volume to include a quote | `0` |
| `--min-oi` | Minimum open interest | `0` |
| `--max-trade-age` | Max age (days) of a quote's last trade | `1` |

Charts (`*.html`) and CSVs are written to `output/`.

**Python API** (programmatic / offline):

```python
import sys; sys.path.insert(0, "src")
from ung_vol_surface import run_analysis

# Offline, deterministic sample data — no network needed:
results = run_analysis(ticker="UNG", use_sample=True, output_dir="output")
print(results["metrics"])          # ATM IV, 25d skew, term slope, vol regime
print(results["mispricing_df"].head())
```

**Web dashboard** (analyze any ticker in the browser):

```bash
python src/app.py          # Flask API on localhost, then open web/index.html
```

`analyze_trade.py` is a worked example: it compares the SVI model IV against the market
IV for a specific contract to argue a rich/cheap case.

## Output

| File (in `output/`) | Description |
| --- | --- |
| `ung_vol_surface_3d.html` | 3D volatility surface mesh + market quotes colored by liquidity |
| `ung_vol_skew.html` | IV smile per expiry: SVI fit, market points, >2σ outliers |
| `ung_vol_term_structure.html` | ATM IV term structure |
| `ung_mispricings_table.html` | Ranked rich/cheap table |
| `ung_mispricings.csv` / `_summary.csv` | Mispricing rows + summary metrics |

## Project structure

```
ung-vol-surface/
├── src/
│   ├── ung_vol_surface.py   # core: data, Black-Scholes IV, SVI calibration, viz, mispricing
│   └── app.py               # Flask API for the web dashboard
├── web/index.html           # browser dashboard
├── analyze_trade.py         # worked single-trade example
├── tests/test_svi_smoke.py  # offline smoke test (sample data -> SVI fit is finite & arb-free)
├── output/                  # generated charts (*.html) and CSVs
├── requirements.txt
├── LICENSE
└── README.md
```

## Limitations & disclaimer

Research/educational tool — **not investment advice**. Fits are only as good as the
input quotes; illiquid strikes and wide wings can distort the surface, and IV from thin
or stale quotes is unreliable. Yahoo Finance data can be delayed or incomplete outside
market hours.

## License

MIT

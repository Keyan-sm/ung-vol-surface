# UNG Options Volatility Surface Tool

Pulls UNG option chain data from Yahoo Finance, fits an SVI volatility surface, and detects mispriced options.

## Project Structure

```
COINS_Vol_Surf/
├── src/                    # Python source files
│   ├── ung_vol_surface.py  # Main analysis script
│   └── app.py              # Flask web dashboard
├── output/                 # Generated charts & data
├── web/                    # Web dashboard HTML
├── Context Files/          # Reference docs
├── requirements.txt
└── README.md
```

## Setup

```bash
pip install yfinance numpy pandas scipy plotly
```

## Usage

```bash
python3 src/ung_vol_surface.py
```

Best results when run during market hours (Mon-Fri 9:30am-4pm ET).

## Output

Charts and CSVs are saved to `output/`:

| File | Description |
|------|-------------|
| `ung_vol_surface_3d.html` | 3D volatility surface mesh |
| `ung_vol_skew.html` | IV smile curves by expiry |
| `ung_vol_term_structure.html` | ATM IV term structure |
| `ung_mispricings_table.html` | Ranked mispricing table |
| `ung_mispricings.csv` | Mispricing data (IV spread, signal, liquidity) |
| `ung_mispricings_summary.csv` | Summary metrics |

**To view charts:** `open output/ung_vol_surface_3d.html`

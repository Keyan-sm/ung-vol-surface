"""
Options Volatility Surface Tool
===============================
Pulls an option chain for any ticker, fits an arbitrage-free SVI surface,
and renders interactive 3D / skew / term-structure visualizations.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize, differential_evolution
from scipy.stats import norm
from datetime import datetime, timedelta
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')


# =============================================================================
# 0. BLACK-SCHOLES IV CALCULATION
# =============================================================================

def bs_price(S, K, T, r, sigma, option_type='call'):
    """
    Black-Scholes option pricing formula.

    Parameters:
    - S: spot price
    - K: strike price
    - T: time to expiration (years)
    - r: risk-free rate
    - sigma: implied volatility
    - option_type: 'call' or 'put'

    Returns: option price
    """
    if T <= 0 or sigma <= 0:
        # Return intrinsic value
        if option_type == 'call':
            return max(0, S - K)
        else:
            return max(0, K - S)

    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    if option_type == 'call':
        price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    else:
        price = K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)

    return price


def calc_iv(price, S, K, T, r, option_type='call', tol=1e-6, max_iter=100):
    """
    Calculate implied volatility using bisection method.

    Parameters:
    - price: market price of option
    - S: spot price
    - K: strike price
    - T: time to expiration (years)
    - r: risk-free rate
    - option_type: 'call' or 'put'

    Returns: implied volatility (or NaN if cannot solve)
    """
    if T <= 0 or price <= 0:
        return np.nan

    # Check intrinsic value bounds
    if option_type == 'call':
        intrinsic = max(0, S - K * np.exp(-r * T))
        max_price = S
    else:
        intrinsic = max(0, K * np.exp(-r * T) - S)
        max_price = K * np.exp(-r * T)

    # Price below intrinsic or above max - no valid IV
    if price < intrinsic - tol or price > max_price + tol:
        return np.nan

    # Bisection search
    iv_low, iv_high = 0.001, 10.0  # 0.1% to 1000% IV range

    for _ in range(max_iter):
        iv_mid = (iv_low + iv_high) / 2
        price_mid = bs_price(S, K, T, r, iv_mid, option_type)

        if abs(price_mid - price) < tol:
            return iv_mid

        if price_mid < price:
            iv_low = iv_mid
        else:
            iv_high = iv_mid

    return iv_mid  # Return best estimate


def calc_iv_vectorized(df, spot, r=0.05, use_mid_price=True):
    """
    Calculate IV for entire DataFrame.

    Parameters:
    - use_mid_price: If True, use bid/ask mid (executable). If False, use lastPrice.
    """
    ivs = []
    for _, row in df.iterrows():
        if use_mid_price:
            # Use executable market price (bid/ask mid)
            price = row.get('mid', 0)
        else:
            # Use last traded price (may be stale)
            price = row.get('lastPrice', row.get('mid', 0))

        if pd.isna(price) or price <= 0:
            ivs.append(np.nan)
            continue

        T = row['T']
        K = row['strike']
        opt_type = row['optionType']

        iv = calc_iv(price, spot, K, T, r, opt_type)
        ivs.append(iv)

    return ivs


# =============================================================================
# 1. DATA INGESTION
# =============================================================================

def generate_sample_option_data(spot=14.50, num_expiries=6):
    """
    Generate realistic sample option chain data for testing.
    Includes realistic IV smile, term structure, and liquidity patterns.
    """
    np.random.seed(42)  # For reproducibility

    # Generate expiration dates (weekly and monthly)
    today = datetime.now()
    expiry_days = [7, 14, 21, 30, 45, 60, 90, 120][:num_expiries]
    expirations = [(today + timedelta(days=d)).strftime('%Y-%m-%d') for d in expiry_days]

    # Strike range around spot
    strike_pcts = np.arange(0.70, 1.35, 0.025)  # 70% to 135% of spot

    all_options = []

    # Base ATM volatility (typical for commodity ETF)
    base_atm_vol = 0.45

    for i, (exp_date, dte) in enumerate(zip(expirations, expiry_days)):
        T = dte / 365.0

        # Term structure: slight contango (upward sloping)
        atm_vol = base_atm_vol * (1 + 0.05 * np.sqrt(T))

        for strike_pct in strike_pcts:
            strike = round(spot * strike_pct, 2)
            moneyness = strike / spot
            log_money = np.log(moneyness)

            # Generate IV with realistic smile (SVI-like)
            # Commodities tend to have call skew (upside premium)
            skew = 0.15  # Positive skew for commodities
            convexity = 0.08

            iv_adjustment = skew * log_money + convexity * log_money**2
            base_iv = atm_vol + iv_adjustment

            # Add some noise
            iv = base_iv * (1 + np.random.normal(0, 0.03))
            iv = max(0.10, min(iv, 1.50))  # Bounds

            # Generate bid/ask with wider spreads for OTM
            otm_factor = abs(log_money)
            spread_pct = 0.05 + 0.15 * otm_factor  # 5-20% spread

            # Simple Black-Scholes-ish price estimate for mid
            # (simplified for sample data)
            intrinsic_call = max(0, spot - strike)
            intrinsic_put = max(0, strike - spot)
            time_value = spot * iv * np.sqrt(T) * 0.4

            for opt_type in ['call', 'put']:
                intrinsic = intrinsic_call if opt_type == 'call' else intrinsic_put
                mid = intrinsic + time_value * (1 - 0.3 * abs(log_money))
                mid = max(0.01, mid)

                spread = mid * spread_pct
                bid = max(0.01, mid - spread/2)
                ask = mid + spread/2

                # Volume/OI - higher for ATM, lower for wings
                base_vol = 500 * np.exp(-3 * log_money**2)
                volume = int(base_vol * (1 + np.random.exponential(0.5)))
                oi = int(volume * (3 + np.random.exponential(2)))

                # Add some random high-volume strikes
                if np.random.random() < 0.1:
                    volume *= 5
                    oi *= 3

                all_options.append({
                    'strike': strike,
                    'optionType': opt_type,
                    'expiration': exp_date,
                    'bid': round(bid, 2),
                    'ask': round(ask, 2),
                    'IV': iv,
                    'volume': volume,
                    'OI': oi,
                    'delta': 0.5 - 0.5 * log_money if opt_type == 'call' else -0.5 - 0.5 * log_money,
                    'gamma': 0.1 * np.exp(-log_money**2),
                    'theta': -0.02 * iv / np.sqrt(T),
                    'vega': 0.1 * np.sqrt(T),
                })

    df = pd.DataFrame(all_options)

    # Calculate derived fields
    df['expiration_dt'] = pd.to_datetime(df['expiration'])
    df['DTE'] = (df['expiration_dt'] - today).dt.days
    df['T'] = df['DTE'] / 365.0
    df['spot'] = spot
    df['moneyness'] = df['strike'] / spot
    df['log_moneyness'] = np.log(df['moneyness'])
    df['mid'] = (df['bid'] + df['ask']) / 2
    df['spread'] = df['ask'] - df['bid']
    df['has_iv'] = True

    return df, spot, expirations


def load_option_data_from_csv(filepath, spot=None):
    """
    Load option chain data from CSV file.

    Expected columns:
    - strike, optionType, expiration, bid, ask, IV (or impliedVolatility),
      volume, OI (or openInterest)

    Optional: spot price can be provided or inferred from data.
    """
    df = pd.read_csv(filepath)

    # Standardize column names
    col_mapping = {
        'impliedVolatility': 'IV',
        'openInterest': 'OI',
        'type': 'optionType',
        'option_type': 'optionType'
    }
    df = df.rename(columns={k: v for k, v in col_mapping.items() if k in df.columns})

    # Infer spot if not provided
    if spot is None:
        # Use ATM strike as proxy
        spot = df['strike'].median()

    # Calculate derived fields
    df['expiration_dt'] = pd.to_datetime(df['expiration'])
    df['DTE'] = (df['expiration_dt'] - datetime.now()).dt.days
    df['T'] = df['DTE'] / 365.0
    df['spot'] = spot
    df['moneyness'] = df['strike'] / spot
    df['log_moneyness'] = np.log(df['moneyness'])
    df['mid'] = (df['bid'] + df['ask']) / 2
    df['spread'] = df['ask'] - df['bid']
    df['has_iv'] = df['IV'].notna() & (df['IV'] > 0)

    expirations = sorted(df['expiration'].unique())

    return df, spot, expirations


def get_option_chain(ticker='UNG', use_sample=False, csv_path=None, spot=None):
    """
    Get option chain data via yfinance API.

    Parameters:
    - ticker: Ticker symbol (e.g., 'UNG', 'USO')
    - use_sample: If True, use sample data (for offline testing only)
    - csv_path: Path to CSV file with option data (alternative source)
    - spot: Override spot price

    Returns DataFrame with all options data.
    """
    if csv_path is not None:
        print("    Loading data from CSV...")
        return load_option_data_from_csv(csv_path, spot)

    if use_sample:
        print("    Using sample data (offline mode)...")
        return generate_sample_option_data(spot=spot or 14.50)

    # PRIMARY: Live yfinance data
    print("    Fetching live data from Yahoo Finance via yfinance...")
    try:
        ticker_obj = yf.Ticker(ticker.upper())

        # Get current spot price and market time
        hist = ticker_obj.history(period="1d")
        spot = hist['Close'].iloc[-1]
        data_date = hist.index[-1].strftime('%Y-%m-%d')
        print(f"    Data from: {data_date} market close")

        # Get all available expiration dates
        expirations = ticker_obj.options

        all_options = []

        for exp_date in expirations:
            try:
                opt_chain = ticker_obj.option_chain(exp_date)

                # Process calls
                calls = opt_chain.calls.copy()
                calls['optionType'] = 'call'
                calls['expiration'] = exp_date

                # Process puts
                puts = opt_chain.puts.copy()
                puts['optionType'] = 'put'
                puts['expiration'] = exp_date

                all_options.append(calls)
                all_options.append(puts)

            except Exception as e:
                print(f"Warning: Could not fetch options for {exp_date}: {e}")
                continue

        if not all_options:
            raise ValueError(f"No option data retrieved for {ticker.upper()}")

        # Combine all options
        df = pd.concat(all_options, ignore_index=True)

        # Calculate days to expiration
        df['expiration_dt'] = pd.to_datetime(df['expiration'])
        df['DTE'] = (df['expiration_dt'] - datetime.now()).dt.days
        df['T'] = df['DTE'] / 365.0

        # Add spot price
        df['spot'] = spot

        # Calculate moneyness (K/S)
        df['moneyness'] = df['strike'] / spot

        # Log moneyness for SVI
        df['log_moneyness'] = np.log(df['moneyness'])

        # Mid price
        df['mid'] = (df['bid'] + df['ask']) / 2

        # Bid-ask spread
        df['spread'] = df['ask'] - df['bid']

        # Clean up column names
        df = df.rename(columns={
            'impliedVolatility': 'IV_yfinance',
            'openInterest': 'OI',
            'lastTradeDate': 'lastTradeDate'
        })

        # Calculate IV from bid/ask mid (executable prices)
        print("    Calculating IV from bid/ask mid using Black-Scholes...")
        df['IV_calculated'] = calc_iv_vectorized(df, spot, r=0.05, use_mid_price=True)

        n_calc_valid = df['IV_calculated'].notna().sum()
        print(f"    Calculated IVs valid: {n_calc_valid}/{len(df)}")

        # Always prefer calculated IV (from actual lastPrice)
        # yfinance IV is often stale/placeholder when markets are closed
        df['IV'] = df['IV_calculated']

        # Only fall back to yfinance IV if calculated is NaN and yfinance looks reasonable
        yf_fallback_mask = (
            df['IV'].isna() &
            df['IV_yfinance'].notna() &
            (df['IV_yfinance'] > 0.05) &  # At least 5%
            (df['IV_yfinance'] < 3.0)      # At most 300%
        )
        df.loc[yf_fallback_mask, 'IV'] = df.loc[yf_fallback_mask, 'IV_yfinance']
        print(f"    Used yfinance fallback for: {yf_fallback_mask.sum()} options")

        # Flag options with valid IV
        df['has_iv'] = df['IV'].notna() & (df['IV'] > 0.01) & (df['IV'] < 5.0)
        print(f"    Final valid IVs: {df['has_iv'].sum()}/{len(df)}")

        return df, spot, expirations

    except Exception as e:
        print(f"    Warning: Could not fetch live data ({e})")
        print("    Falling back to sample data...")
        return generate_sample_option_data(spot=spot or 14.50)


# Backward-compatible alias; the chain loader was named get_ung_option_chain originally.
get_ung_option_chain = get_option_chain


def filter_options_for_fitting(df, min_volume=0, min_oi=0, max_last_trade_age_days=None):
    """
    Filter options for SVI fitting based on liquidity and freshness criteria.

    Parameters:
    - min_volume: Minimum volume (set to 0 to disable)
    - min_oi: Minimum open interest (set to 0 to disable)
    - max_last_trade_age_days: Maximum age of last trade in days (set to None to disable)
    """
    mask = (
        df['has_iv'] &
        (df['volume'] >= min_volume) &
        (df['OI'] >= min_oi) &
        (df['IV'] > 0.01) &  # Minimum 1% IV
        (df['IV'] < 5.0) &   # Maximum 500% IV (sanity check)
        (df['DTE'] > 0)      # Not expired
    )

    # Freshness filter: exclude options with stale last trade dates
    if max_last_trade_age_days is not None and 'lastTradeDate' in df.columns:
        now = pd.Timestamp.now(tz='UTC')
        df['lastTradeDate_dt'] = pd.to_datetime(df['lastTradeDate'], utc=True, errors='coerce')
        trade_age_days = (now - df['lastTradeDate_dt']).dt.total_seconds() / 86400
        mask &= (trade_age_days <= max_last_trade_age_days) | df['lastTradeDate_dt'].isna()

    return df[mask].copy()


# =============================================================================
# 2. SVI SURFACE CALIBRATION
# =============================================================================

def svi_total_variance(k, a, b, rho, m, sigma):
    """
    SVI parameterization for total variance.
    w(k) = a + b * [rho*(k-m) + sqrt((k-m)^2 + sigma^2)]

    Parameters:
    - k: log-moneyness (log(K/F))
    - a, b, rho, m, sigma: SVI parameters

    Returns:
    - Total variance w = sigma^2 * T
    """
    return a + b * (rho * (k - m) + np.sqrt((k - m)**2 + sigma**2))


def svi_implied_vol(k, T, a, b, rho, m, sigma):
    """
    Convert SVI total variance to implied volatility.
    """
    w = svi_total_variance(k, a, b, rho, m, sigma)
    # Ensure non-negative variance
    w = np.maximum(w, 1e-10)
    return np.sqrt(w / T)


def svi_objective(params, k, market_iv, T, weights):
    """
    Weighted least squares objective for SVI calibration.
    """
    a, b, rho, m, sigma = params

    # Calculate model IV
    model_iv = svi_implied_vol(k, T, a, b, rho, m, sigma)

    # Weighted squared errors
    errors = weights * (model_iv - market_iv)**2

    return np.sum(errors)


def check_svi_arbitrage(a, b, rho, m, sigma):
    """
    Check SVI arbitrage constraints:
    1. b >= 0
    2. |rho| < 1
    3. sigma > 0
    4. a + b*sigma*sqrt(1-rho^2) >= 0 (ensures w(k) >= 0 for all k)
    """
    if b < 0:
        return False
    if abs(rho) >= 1:
        return False
    if sigma <= 0:
        return False
    if a + b * sigma * np.sqrt(1 - rho**2) < 0:
        return False
    return True


def calibrate_svi_slice(k, market_iv, T, weights=None):
    """
    Calibrate SVI parameters for a single expiry slice.
    Uses weighted least squares with volume-based weights.

    Returns:
    - params: (a, b, rho, m, sigma)
    - fit_quality: dict with RMSE and other metrics
    """
    if weights is None:
        weights = np.ones(len(k))

    # Normalize weights
    weights = weights / np.sum(weights)

    # Initial guess
    atm_var = np.mean(market_iv[np.abs(k) < 0.1])**2 * T if len(market_iv[np.abs(k) < 0.1]) > 0 else np.mean(market_iv)**2 * T

    x0 = [
        atm_var,     # a: ATM total variance
        0.1,         # b: slope
        -0.3,        # rho: skew (typically negative for equity)
        0.0,         # m: shift
        0.1          # sigma: curvature
    ]

    # Bounds to ensure arbitrage-free
    bounds = [
        (-0.5, 2.0),    # a
        (0.001, 2.0),   # b
        (-0.99, 0.99),  # rho
        (-0.5, 0.5),    # m
        (0.001, 2.0)    # sigma
    ]

    # Constraint for no-arbitrage
    def constraint_func(params):
        a, b, rho, m, sigma = params
        return a + b * sigma * np.sqrt(1 - rho**2)

    constraints = {'type': 'ineq', 'fun': constraint_func}

    try:
        # Try differential evolution for global optimization
        result = differential_evolution(
            svi_objective,
            bounds=bounds,
            args=(k, market_iv, T, weights),
            seed=42,
            maxiter=500,
            tol=1e-8,
            polish=True
        )
        params = result.x

        # Refine with local optimizer
        result_local = minimize(
            svi_objective,
            params,
            args=(k, market_iv, T, weights),
            method='SLSQP',
            bounds=bounds,
            constraints=constraints,
            options={'maxiter': 500}
        )

        if result_local.fun < result.fun:
            params = result_local.x

    except Exception as e:
        print(f"Optimization warning: {e}")
        params = x0

    # Calculate fit quality
    model_iv = svi_implied_vol(k, T, *params)
    residuals = model_iv - market_iv
    rmse = np.sqrt(np.mean(residuals**2))
    mae = np.mean(np.abs(residuals))

    fit_quality = {
        'rmse': rmse,
        'mae': mae,
        'max_error': np.max(np.abs(residuals)),
        'arbitrage_free': check_svi_arbitrage(*params)
    }

    return params, fit_quality


def calibrate_full_surface(df, min_volume=0, min_oi=0, max_last_trade_age_days=1):
    """
    Calibrate SVI for all expiries.
    Returns dict of parameters keyed by expiration date.

    Parameters:
    - min_volume: Minimum volume filter
    - min_oi: Minimum open interest filter
    - max_last_trade_age_days: Maximum age of last trade (None to disable)
    """
    surface_params = {}
    fit_qualities = {}

    # Filter for fitting
    fit_df = filter_options_for_fitting(df, min_volume, min_oi, max_last_trade_age_days)

    # Group by expiration
    for exp, group in fit_df.groupby('expiration'):
        if len(group) < 5:  # Need at least 5 points to fit
            continue

        T = group['T'].iloc[0]
        if T <= 0:
            continue

        k = group['log_moneyness'].values
        iv = group['IV'].values

        # Weight by sqrt(volume)
        vol = group['volume'].fillna(1).values
        weights = np.sqrt(vol + 1)

        params, quality = calibrate_svi_slice(k, iv, T, weights)

        surface_params[exp] = {
            'params': params,
            'T': T,
            'DTE': group['DTE'].iloc[0]
        }
        fit_qualities[exp] = quality

        print(f"Calibrated {exp}: RMSE={quality['rmse']:.4f}, Arb-free={quality['arbitrage_free']}")

    return surface_params, fit_qualities


def interpolate_surface(K, T, spot, surface_params):
    """
    Interpolate IV for any strike K and time T using calibrated surface.
    Uses linear interpolation between expiry slices.
    """
    if not surface_params:
        return np.nan

    k = np.log(K / spot)

    # Get sorted expiries
    expiries = sorted(surface_params.keys(), key=lambda x: surface_params[x]['T'])
    Ts = [surface_params[e]['T'] for e in expiries]

    # Find bracketing expiries
    if T <= Ts[0]:
        # Extrapolate using first expiry
        params = surface_params[expiries[0]]['params']
        return svi_implied_vol(k, T, *params)
    elif T >= Ts[-1]:
        # Extrapolate using last expiry
        params = surface_params[expiries[-1]]['params']
        return svi_implied_vol(k, T, *params)
    else:
        # Interpolate
        for i in range(len(Ts) - 1):
            if Ts[i] <= T <= Ts[i+1]:
                w = (T - Ts[i]) / (Ts[i+1] - Ts[i])
                params1 = surface_params[expiries[i]]['params']
                params2 = surface_params[expiries[i+1]]['params']

                iv1 = svi_implied_vol(k, Ts[i], *params1)
                iv2 = svi_implied_vol(k, Ts[i+1], *params2)

                # Interpolate in variance space
                var1 = iv1**2 * Ts[i]
                var2 = iv2**2 * Ts[i+1]
                var_interp = (1-w) * var1 + w * var2

                return np.sqrt(var_interp / T)

    return np.nan


# =============================================================================
# 3. VISUALIZATION
# =============================================================================

def create_3d_surface_plot(df, surface_params, spot, ticker='UNG', min_volume=0, min_oi=0, max_last_trade_age_days=1):
    """
    Create 3D mesh plot of volatility surface.
    X = moneyness (K/S), Y = DTE, Z = IV
    Overlay market quotes as scatter points, colored by liquidity.
    """
    # Create mesh grid
    moneyness_range = np.linspace(0.7, 1.3, 50)

    # Get DTE range from data
    expiries = sorted(surface_params.keys(), key=lambda x: surface_params[x]['DTE'])
    dte_values = [surface_params[e]['DTE'] for e in expiries]
    dte_range = np.linspace(min(dte_values), max(dte_values), 30)

    M, D = np.meshgrid(moneyness_range, dte_range)
    IV_surface = np.zeros_like(M)

    # Calculate IV for each point on the grid
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            K = M[i, j] * spot
            T = D[i, j] / 365.0
            IV_surface[i, j] = interpolate_surface(K, T, spot, surface_params)

    # Handle NaN values
    IV_surface = np.nan_to_num(IV_surface, nan=np.nanmean(IV_surface))

    fig = go.Figure()

    # Add surface
    fig.add_trace(go.Surface(
        x=M, y=D, z=IV_surface * 100,  # Convert to percentage
        colorscale='Viridis',
        opacity=0.8,
        name='SVI Surface',
        showscale=True,
        colorbar=dict(title='IV (%)', x=1.02)
    ))

    # Add market data points
    fit_df = filter_options_for_fitting(df, min_volume, min_oi, max_last_trade_age_days)
    if len(fit_df) > 0:
        # Color by liquidity (log of volume * OI)
        liquidity = np.log1p(fit_df['volume'].fillna(0) * fit_df['OI'].fillna(0) + 1)

        fig.add_trace(go.Scatter3d(
            x=fit_df['moneyness'],
            y=fit_df['DTE'],
            z=fit_df['IV'] * 100,
            mode='markers',
            marker=dict(
                size=4,
                color=liquidity,
                colorscale='Hot',
                opacity=0.7,
                colorbar=dict(title='Liquidity', x=1.15)
            ),
            name='Market Quotes',
            text=[f"Strike: {s:.2f}<br>IV: {iv:.1%}<br>Vol: {v}<br>OI: {oi}"
                  for s, iv, v, oi in zip(fit_df['strike'], fit_df['IV'],
                                          fit_df['volume'], fit_df['OI'])],
            hoverinfo='text'
        ))

    fig.update_layout(
        title=dict(
            text=f'{ticker.upper()} Implied Volatility Surface (Spot: ${spot:.2f})',
            font=dict(size=20)
        ),
        scene=dict(
            xaxis_title='Moneyness (K/S)',
            yaxis_title='Days to Expiry',
            zaxis_title='Implied Volatility (%)',
            camera=dict(eye=dict(x=1.5, y=-1.5, z=0.8))
        ),
        width=1000,
        height=800,
        margin=dict(l=0, r=0, t=50, b=0)
    )

    return fig


def create_skew_plots(df, surface_params, spot, min_volume=0, min_oi=0, max_last_trade_age_days=1):
    """
    Create skew curves: IV vs strike for each expiry.
    Shows SVI fit + market data points, highlights outliers.
    """
    fit_df = filter_options_for_fitting(df, min_volume, min_oi, max_last_trade_age_days)
    expiries = sorted(surface_params.keys(), key=lambda x: surface_params[x]['DTE'])

    n_expiries = min(len(expiries), 6)  # Show up to 6 expiries

    if n_expiries == 0:
        return go.Figure().update_layout(title="No data available for skew plots")

    rows = (n_expiries + 1) // 2
    cols = 2 if n_expiries > 1 else 1

    fig = make_subplots(
        rows=rows, cols=cols,
        subplot_titles=[f"{e} (DTE: {surface_params[e]['DTE']})" for e in expiries[:n_expiries]],
        vertical_spacing=0.12,
        horizontal_spacing=0.1
    )

    for idx, exp in enumerate(expiries[:n_expiries]):
        row = idx // 2 + 1
        col = idx % 2 + 1

        exp_data = fit_df[fit_df['expiration'] == exp]
        params = surface_params[exp]['params']
        T = surface_params[exp]['T']

        # Generate smooth SVI curve
        k_range = np.linspace(exp_data['log_moneyness'].min() - 0.1,
                             exp_data['log_moneyness'].max() + 0.1, 100)
        strike_range = spot * np.exp(k_range)
        iv_fit = svi_implied_vol(k_range, T, *params)

        # Add SVI fit line
        fig.add_trace(
            go.Scatter(x=strike_range, y=iv_fit * 100, mode='lines',
                      name=f'SVI Fit', line=dict(color='blue', width=2),
                      showlegend=(idx == 0)),
            row=row, col=col
        )

        # Calculate residuals for outlier detection
        model_iv = svi_implied_vol(exp_data['log_moneyness'].values, T, *params)
        residuals = exp_data['IV'].values - model_iv
        std_resid = np.std(residuals)

        # Normal points
        normal_mask = np.abs(residuals) <= 2 * std_resid
        outlier_mask = ~normal_mask

        # Add market data points
        fig.add_trace(
            go.Scatter(x=exp_data.loc[normal_mask, 'strike'],
                      y=exp_data.loc[normal_mask, 'IV'] * 100,
                      mode='markers', name='Market IV',
                      marker=dict(color='green', size=8, opacity=0.7),
                      showlegend=(idx == 0)),
            row=row, col=col
        )

        # Highlight outliers
        if outlier_mask.any():
            fig.add_trace(
                go.Scatter(x=exp_data.loc[outlier_mask, 'strike'],
                          y=exp_data.loc[outlier_mask, 'IV'] * 100,
                          mode='markers', name='Outliers (>2σ)',
                          marker=dict(color='red', size=10, symbol='x'),
                          showlegend=(idx == 0)),
                row=row, col=col
            )

        # Add ATM line
        fig.add_vline(x=spot, line_dash="dash", line_color="gray",
                     row=row, col=col)

    fig.update_layout(
        title=dict(text='Volatility Skew by Expiry', font=dict(size=20)),
        height=300 * rows,
        width=1000,
        showlegend=True,
        legend=dict(x=1.02, y=1)
    )

    # Update axis labels
    fig.update_xaxes(title_text="Strike")
    fig.update_yaxes(title_text="IV (%)")

    return fig


def create_term_structure_plot(df, surface_params, spot, ticker='UNG', min_volume=0, min_oi=0, max_last_trade_age_days=1):
    """
    Create term structure plot: ATM IV vs time to expiry.
    Shows current ATM IVs across expirations.
    """
    if not surface_params:
        return go.Figure().update_layout(title="No data available for term structure")

    expiries = sorted(surface_params.keys(), key=lambda x: surface_params[x]['DTE'])

    atm_ivs = []
    dtes = []

    for exp in expiries:
        params = surface_params[exp]['params']
        T = surface_params[exp]['T']
        dte = surface_params[exp]['DTE']

        # ATM is k=0 (log_moneyness = 0)
        atm_iv = svi_implied_vol(0, T, *params)
        atm_ivs.append(atm_iv * 100)
        dtes.append(dte)

    fig = go.Figure()

    # ATM IV term structure
    fig.add_trace(go.Scatter(
        x=dtes, y=atm_ivs,
        mode='lines+markers',
        name='ATM IV',
        line=dict(color='blue', width=2),
        marker=dict(size=10)
    ))

    # Add actual market ATM data points
    fit_df = filter_options_for_fitting(df, min_volume, min_oi, max_last_trade_age_days)
    atm_mask = (fit_df['moneyness'] > 0.95) & (fit_df['moneyness'] < 1.05)
    atm_data = fit_df[atm_mask].groupby('expiration').agg({
        'IV': 'mean',
        'DTE': 'first'
    }).reset_index()

    fig.add_trace(go.Scatter(
        x=atm_data['DTE'], y=atm_data['IV'] * 100,
        mode='markers',
        name='Market ATM IV',
        marker=dict(color='green', size=8, opacity=0.7)
    ))

    fig.update_layout(
        title=dict(text=f'{ticker.upper()} ATM Volatility Term Structure (Spot: ${spot:.2f})', font=dict(size=20)),
        xaxis_title='Days to Expiry',
        yaxis_title='ATM Implied Volatility (%)',
        height=500,
        width=900,
        showlegend=True
    )

    return fig


# =============================================================================
# 4. MISPRICING DETECTION
# =============================================================================

def detect_mispricings(df, surface_params, spot, threshold_vols=1.0, min_volume=0, min_oi=0, max_last_trade_age_days=1):
    """
    Detect mispriced options by comparing market IV to model IV.
    Flag anomalies where |spread| > max(threshold_vols, bid-ask width).

    Returns ranked DataFrame of rich/cheap strikes with liquidity metrics.

    Parameters:
    - threshold_vols: Threshold in vol points for mispricing detection
    - min_volume: Minimum volume filter
    - min_oi: Minimum open interest filter
    - max_last_trade_age_days: Maximum age of last trade (None to disable)
    """
    fit_df = filter_options_for_fitting(df, min_volume, min_oi, max_last_trade_age_days)

    if len(fit_df) == 0 or not surface_params:
        return pd.DataFrame()

    results = []

    for _, row in fit_df.iterrows():
        exp = row['expiration']
        if exp not in surface_params:
            continue

        params = surface_params[exp]['params']
        T = surface_params[exp]['T']
        k = row['log_moneyness']

        model_iv = svi_implied_vol(k, T, *params)
        market_iv = row['IV']

        # IV spread (market - model)
        iv_spread = market_iv - model_iv

        # Bid-ask spread in IV terms (approximate)
        ba_spread = row['spread'] / row['mid'] * market_iv if row['mid'] > 0 else 0.01

        # Threshold: max of fixed threshold or bid-ask width
        threshold = max(threshold_vols / 100, ba_spread)

        # Check if mispriced
        is_mispriced = abs(iv_spread) > threshold

        if is_mispriced:
            results.append({
                'expiration': exp,
                'DTE': row['DTE'],
                'strike': row['strike'],
                'optionType': row['optionType'],
                'moneyness': row['moneyness'],
                'market_IV': market_iv,
                'model_IV': model_iv,
                'IV_spread': iv_spread,
                'IV_spread_pct': iv_spread / model_iv * 100,
                'signal': 'CHEAP' if iv_spread < 0 else 'RICH',
                'bid': row['bid'],
                'ask': row['ask'],
                'mid': row['mid'],
                'volume': row['volume'],
                'OI': row['OI'],
                'ba_spread': row['spread'],
                'liquidity_score': np.log1p(row['volume'] * row['OI'] + 1)
            })

    if not results:
        return pd.DataFrame()

    result_df = pd.DataFrame(results)

    # Sort by absolute IV spread (most mispriced first)
    result_df['abs_spread'] = abs(result_df['IV_spread'])
    result_df = result_df.sort_values('abs_spread', ascending=False)
    result_df = result_df.drop('abs_spread', axis=1)

    return result_df


def create_mispricing_table(mispricing_df):
    """
    Create a formatted table visualization of mispricings.
    """
    if len(mispricing_df) == 0:
        return go.Figure().update_layout(title="No mispricings detected")

    # Select top 20 mispricings
    display_df = mispricing_df.head(20).copy()

    # Format for display
    display_df['market_IV'] = (display_df['market_IV'] * 100).round(2)
    display_df['model_IV'] = (display_df['model_IV'] * 100).round(2)
    display_df['IV_spread'] = (display_df['IV_spread'] * 100).round(2)
    display_df['IV_spread_pct'] = display_df['IV_spread_pct'].round(1)

    # Color coding
    colors = ['lightgreen' if s == 'CHEAP' else 'lightcoral' for s in display_df['signal']]

    fig = go.Figure(data=[go.Table(
        header=dict(
            values=['Exp', 'DTE', 'Strike', 'Type', 'Mkt IV%', 'Model IV%',
                   'Spread', 'Signal', 'Bid', 'Ask', 'Vol', 'OI'],
            fill_color='darkblue',
            font=dict(color='white', size=12),
            align='center'
        ),
        cells=dict(
            values=[
                display_df['expiration'],
                display_df['DTE'],
                display_df['strike'].round(2),
                display_df['optionType'],
                display_df['market_IV'],
                display_df['model_IV'],
                display_df['IV_spread'],
                display_df['signal'],
                display_df['bid'].round(2),
                display_df['ask'].round(2),
                display_df['volume'].fillna(0).astype(int),
                display_df['OI'].fillna(0).astype(int)
            ],
            fill_color=[colors] * 12,
            align='center',
            font=dict(size=11)
        )
    )])

    fig.update_layout(
        title=dict(text='Mispriced Options (Ranked by |IV Spread|)', font=dict(size=18)),
        height=600,
        width=1100
    )

    return fig


# =============================================================================
# 5. SUMMARY METRICS
# =============================================================================

def calculate_summary_metrics(df, surface_params, spot):
    """
    Calculate summary metrics: skew, term structure slope, vol regime.
    """
    if not surface_params:
        return {}

    expiries = sorted(surface_params.keys(), key=lambda x: surface_params[x]['DTE'])

    # ATM IV for shortest expiry
    first_exp = expiries[0]
    T1 = surface_params[first_exp]['T']
    params1 = surface_params[first_exp]['params']
    atm_iv_front = svi_implied_vol(0, T1, *params1)

    # 25 delta skew (approximate using fixed moneyness)
    # 25 delta put is roughly 0.9 moneyness, 25 delta call is roughly 1.1
    iv_25d_put = svi_implied_vol(np.log(0.9), T1, *params1)
    iv_25d_call = svi_implied_vol(np.log(1.1), T1, *params1)
    skew_25d = (iv_25d_put - iv_25d_call) * 100  # In vol points

    # Term structure slope
    if len(expiries) >= 2:
        last_exp = expiries[-1]
        T2 = surface_params[last_exp]['T']
        params2 = surface_params[last_exp]['params']
        atm_iv_back = svi_implied_vol(0, T2, *params2)
        term_slope = (atm_iv_back - atm_iv_front) / (T2 - T1) * 100  # Annualized
    else:
        atm_iv_back = atm_iv_front
        term_slope = 0

    # Vol regime classification
    if atm_iv_front < 0.20:
        vol_regime = "LOW"
    elif atm_iv_front < 0.35:
        vol_regime = "NORMAL"
    elif atm_iv_front < 0.50:
        vol_regime = "ELEVATED"
    else:
        vol_regime = "HIGH"

    metrics = {
        'spot_price': spot,
        'front_month_atm_iv': atm_iv_front * 100,
        'back_month_atm_iv': atm_iv_back * 100,
        '25d_skew': skew_25d,
        'term_structure_slope': term_slope,
        'vol_regime': vol_regime,
        'num_expiries': len(expiries),
        'front_expiry': first_exp,
        'back_expiry': expiries[-1] if len(expiries) > 1 else first_exp
    }

    return metrics


# =============================================================================
# 6. MAIN DASHBOARD
# =============================================================================

def create_dashboard(df, surface_params, spot, mispricing_df, metrics, ticker='UNG', min_volume=0, min_oi=0, max_last_trade_age_days=1):
    """
    Create combined interactive dashboard with all visualizations.
    """
    from plotly.subplots import make_subplots

    # Create individual plots
    surface_fig = create_3d_surface_plot(df, surface_params, spot, ticker, min_volume, min_oi, max_last_trade_age_days)
    skew_fig = create_skew_plots(df, surface_params, spot, min_volume, min_oi, max_last_trade_age_days)
    term_fig = create_term_structure_plot(df, surface_params, spot, ticker, min_volume, min_oi, max_last_trade_age_days)
    mispricing_fig = create_mispricing_table(mispricing_df)

    return {
        'surface': surface_fig,
        'skew': skew_fig,
        'term_structure': term_fig,
        'mispricings': mispricing_fig
    }


def export_to_csv(mispricing_df, metrics, output_path):
    """
    Export mispricing data and metrics to CSV.
    """
    # Export mispricings
    if len(mispricing_df) > 0:
        mispricing_df.to_csv(output_path, index=False)
        print(f"Exported {len(mispricing_df)} mispriced options to {output_path}")

    # Export summary
    summary_path = output_path.replace('.csv', '_summary.csv')
    pd.DataFrame([metrics]).to_csv(summary_path, index=False)
    print(f"Exported summary metrics to {summary_path}")


# =============================================================================
# 7. MAIN EXECUTION
# =============================================================================

def run_analysis(ticker='UNG', export_csv=True, output_dir='.', use_sample=False, csv_path=None,
                  min_volume=0, min_oi=0, max_last_trade_age_days=1):
    """
    Run complete volatility surface analysis.

    Parameters:
    - ticker: Ticker symbol (e.g., 'UNG', 'USO')
    - export_csv: Export mispricing data to CSV
    - output_dir: Directory for output files
    - use_sample: Use sample data instead of live API (for testing only)
    - csv_path: Load data from CSV file instead of API
    - min_volume: Minimum volume filter (set to 0 to disable)
    - min_oi: Minimum open interest filter (set to 0 to disable)
    - max_last_trade_age_days: Maximum age of last trade in days (set to None to disable freshness filter)
    """
    print("=" * 60)
    print(f"{ticker.upper()} OPTIONS VOLATILITY SURFACE ANALYSIS")
    print("=" * 60)

    # 1. Data Ingestion
    print(f"\n[1/5] Fetching {ticker.upper()} option chain data...")
    df, spot, expirations = get_option_chain(ticker=ticker, use_sample=use_sample, csv_path=csv_path)
    print(f"    Spot price: ${spot:.2f}")
    print(f"    Expirations available: {len(expirations)}")
    print(f"    Total options: {len(df)}")

    # 2. Surface Calibration
    print("\n[2/5] Calibrating SVI volatility surface...")
    print(f"    Filters: min_volume={min_volume}, min_oi={min_oi}, max_trade_age={max_last_trade_age_days} days")
    surface_params, fit_qualities = calibrate_full_surface(df, min_volume, min_oi, max_last_trade_age_days)
    print(f"    Calibrated {len(surface_params)} expiry slices")

    # 3. Summary Metrics
    print("\n[3/5] Calculating summary metrics...")
    metrics = calculate_summary_metrics(df, surface_params, spot)
    print(f"    Front ATM IV: {metrics.get('front_month_atm_iv', 'N/A'):.1f}%")
    print(f"    25D Skew: {metrics.get('25d_skew', 'N/A'):.2f} vol pts")
    print(f"    Term Slope: {metrics.get('term_structure_slope', 'N/A'):.2f}")
    print(f"    Vol Regime: {metrics.get('vol_regime', 'N/A')}")

    # 4. Mispricing Detection
    print("\n[4/5] Detecting mispricings...")
    mispricing_df = detect_mispricings(df, surface_params, spot, threshold_vols=1.0,
                                       min_volume=min_volume, min_oi=min_oi,
                                       max_last_trade_age_days=max_last_trade_age_days)
    n_cheap = len(mispricing_df[mispricing_df['signal'] == 'CHEAP'])
    n_rich = len(mispricing_df[mispricing_df['signal'] == 'RICH'])
    print(f"    Found {len(mispricing_df)} mispriced options")
    print(f"    CHEAP: {n_cheap}, RICH: {n_rich}")

    # 5. Create Visualizations
    print("\n[5/5] Creating visualizations...")
    dashboard = create_dashboard(df, surface_params, spot, mispricing_df, metrics, ticker,
                                 min_volume, min_oi, max_last_trade_age_days)

    # Save HTML files
    ticker_lower = ticker.lower()
    dashboard['surface'].write_html(f"{output_dir}/{ticker_lower}_vol_surface_3d.html")
    dashboard['skew'].write_html(f"{output_dir}/{ticker_lower}_vol_skew.html")
    dashboard['term_structure'].write_html(f"{output_dir}/{ticker_lower}_vol_term_structure.html")
    dashboard['mispricings'].write_html(f"{output_dir}/{ticker_lower}_mispricings_table.html")

    print(f"\n    Saved: {ticker_lower}_vol_surface_3d.html")
    print(f"    Saved: {ticker_lower}_vol_skew.html")
    print(f"    Saved: {ticker_lower}_vol_term_structure.html")
    print(f"    Saved: {ticker_lower}_mispricings_table.html")

    # Export CSV
    if export_csv and len(mispricing_df) > 0:
        export_to_csv(mispricing_df, metrics, f"{output_dir}/{ticker_lower}_mispricings.csv")

    print("\n" + "=" * 60)
    print("ANALYSIS COMPLETE")
    print("=" * 60)

    return {
        'df': df,
        'spot': spot,
        'surface_params': surface_params,
        'fit_qualities': fit_qualities,
        'mispricing_df': mispricing_df,
        'metrics': metrics,
        'dashboard': dashboard
    }


if __name__ == "__main__":
    import os
    import argparse

    parser = argparse.ArgumentParser(description='Options Volatility Surface Analysis')
    parser.add_argument('--ticker', type=str, default='UNG', help='Ticker symbol (default: UNG)')
    parser.add_argument('--min-volume', type=int, default=0, help='Minimum volume filter (default: 0)')
    parser.add_argument('--min-oi', type=int, default=0, help='Minimum open interest filter (default: 0)')
    parser.add_argument('--max-trade-age', type=int, default=1, help='Max last trade age in days (default: 1)')
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(script_dir, '..', 'output')
    os.makedirs(output_dir, exist_ok=True)

    # Run with filters for executable opportunities
    results = run_analysis(
        ticker=args.ticker,
        export_csv=True,
        output_dir=output_dir,
        min_volume=args.min_volume,
        min_oi=args.min_oi,
        max_last_trade_age_days=args.max_trade_age
    )

"""
Flask backend for Volatility Surface Analysis
Provides API endpoint for analyzing any ticker symbol
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import pandas as pd
from scipy.optimize import minimize, differential_evolution
from datetime import datetime
import yfinance as yf
import plotly.graph_objects as go
import plotly.utils
import json
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)
CORS(app)  # Enable CORS for React frontend


# Import core functions from ung_vol_surface.py
def svi_total_variance(k, a, b, rho, m, sigma):
    return a + b * (rho * (k - m) + np.sqrt((k - m)**2 + sigma**2))


def svi_implied_vol(k, T, a, b, rho, m, sigma):
    w = svi_total_variance(k, a, b, rho, m, sigma)
    w = np.maximum(w, 1e-10)
    return np.sqrt(w / T)


def svi_objective(params, k, market_iv, T, weights):
    a, b, rho, m, sigma = params
    model_iv = svi_implied_vol(k, T, a, b, rho, m, sigma)
    errors = weights * (model_iv - market_iv)**2
    return np.sum(errors)


def check_svi_arbitrage(a, b, rho, m, sigma):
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
    if weights is None:
        weights = np.ones(len(k))

    weights = weights / np.sum(weights)

    atm_var = np.mean(market_iv[np.abs(k) < 0.1])**2 * T if len(market_iv[np.abs(k) < 0.1]) > 0 else np.mean(market_iv)**2 * T

    x0 = [atm_var, 0.1, -0.3, 0.0, 0.1]

    bounds = [
        (-0.5, 2.0),
        (0.001, 2.0),
        (-0.99, 0.99),
        (-0.5, 0.5),
        (0.001, 2.0)
    ]

    def constraint_func(params):
        a, b, rho, m, sigma = params
        return a + b * sigma * np.sqrt(1 - rho**2)

    constraints = {'type': 'ineq', 'fun': constraint_func}

    try:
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
        params = x0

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


def generate_sample_data(ticker_symbol, spot=None):
    """Generate realistic sample option data for testing"""
    np.random.seed(hash(ticker_symbol) % 2**32)

    if spot is None:
        spot_prices = {'SPY': 580.0, 'UNG': 16.90, 'QQQ': 520.0, 'AAPL': 185.0, 'TSLA': 350.0}
        spot = spot_prices.get(ticker_symbol, 100.0)

    today = datetime.now()
    expiry_days = [7, 14, 21, 30, 45, 60, 90, 120, 150, 180, 210, 240, 365]
    expirations = [(today + pd.Timedelta(days=d)).strftime('%Y-%m-%d') for d in expiry_days]

    strike_pcts = np.arange(0.70, 1.35, 0.025)
    all_options = []

    base_atm_vol = 0.30 if ticker_symbol in ['SPY', 'QQQ'] else 0.55

    for i, (exp_date, dte) in enumerate(zip(expirations, expiry_days)):
        T = dte / 365.0
        atm_vol = base_atm_vol * (1 + 0.05 * np.sqrt(T))

        for strike_pct in strike_pcts:
            strike = round(spot * strike_pct, 2)
            moneyness = strike / spot
            log_money = np.log(moneyness)

            skew = -0.10 if ticker_symbol in ['SPY', 'QQQ'] else 0.15
            convexity = 0.08

            iv_adjustment = skew * log_money + convexity * log_money**2
            base_iv = atm_vol + iv_adjustment
            iv = base_iv * (1 + np.random.normal(0, 0.03))
            iv = max(0.10, min(iv, 1.50))

            otm_factor = abs(log_money)
            spread_pct = 0.05 + 0.15 * otm_factor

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

                base_vol = 500 * np.exp(-3 * log_money**2)
                volume = int(base_vol * (1 + np.random.exponential(0.5)))
                oi = int(volume * (3 + np.random.exponential(2)))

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
                })

    df = pd.DataFrame(all_options)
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


def get_option_chain(ticker_symbol):
    """Fetch option chain for any ticker"""
    try:
        ticker = yf.Ticker(ticker_symbol)
        spot = ticker.history(period="1d")['Close'].iloc[-1]
        expirations = ticker.options

        all_options = []

        for exp_date in expirations:
            try:
                opt_chain = ticker.option_chain(exp_date)

                calls = opt_chain.calls.copy()
                calls['optionType'] = 'call'
                calls['expiration'] = exp_date

                puts = opt_chain.puts.copy()
                puts['optionType'] = 'put'
                puts['expiration'] = exp_date

                all_options.append(calls)
                all_options.append(puts)

            except Exception:
                continue

        if not all_options:
            raise ValueError(f"No option data retrieved for {ticker_symbol}")

        df = pd.concat(all_options, ignore_index=True)

        df['expiration_dt'] = pd.to_datetime(df['expiration'])
        df['DTE'] = (df['expiration_dt'] - datetime.now()).dt.days
        df['T'] = df['DTE'] / 365.0
        df['spot'] = spot
        df['moneyness'] = df['strike'] / spot
        df['log_moneyness'] = np.log(df['moneyness'])
        df['mid'] = (df['bid'] + df['ask']) / 2
        df['spread'] = df['ask'] - df['bid']
        df['has_iv'] = df['impliedVolatility'].notna() & (df['impliedVolatility'] > 0)

        df = df.rename(columns={
            'impliedVolatility': 'IV',
            'openInterest': 'OI'
        })

        return df, spot, expirations

    except Exception as e:
        print(f"Yahoo Finance failed ({str(e)}), using sample data for {ticker_symbol}")
        return generate_sample_data(ticker_symbol)


def filter_options(df):
    """Filter options for fitting"""
    mask = (
        df['has_iv'] &
        (df['IV'] > 0.01) &
        (df['IV'] < 5.0) &
        (df['DTE'] > 0)
    )
    return df[mask].copy()


def calibrate_surface(df):
    """Calibrate SVI surface"""
    surface_params = {}
    fit_qualities = {}

    fit_df = filter_options(df)

    for exp, group in fit_df.groupby('expiration'):
        if len(group) < 5:
            continue

        T = group['T'].iloc[0]
        if T <= 0:
            continue

        k = group['log_moneyness'].values
        iv = group['IV'].values

        vol = group['volume'].fillna(1).values
        weights = np.sqrt(vol + 1)

        params, quality = calibrate_svi_slice(k, iv, T, weights)

        surface_params[exp] = {
            'params': params.tolist(),  # Convert to list for JSON
            'T': float(T),
            'DTE': int(group['DTE'].iloc[0])
        }
        fit_qualities[exp] = {
            'rmse': float(quality['rmse']),
            'arbitrage_free': quality['arbitrage_free']
        }

    return surface_params, fit_qualities


def interpolate_surface(K, T, spot, surface_params):
    """Interpolate IV for any strike K and time T"""
    if not surface_params:
        return np.nan

    k = np.log(K / spot)

    expiries = sorted(surface_params.keys(), key=lambda x: surface_params[x]['T'])
    Ts = [surface_params[e]['T'] for e in expiries]

    if T <= Ts[0]:
        params = surface_params[expiries[0]]['params']
        return svi_implied_vol(k, T, *params)
    elif T >= Ts[-1]:
        params = surface_params[expiries[-1]]['params']
        return svi_implied_vol(k, T, *params)
    else:
        for i in range(len(Ts) - 1):
            if Ts[i] <= T <= Ts[i+1]:
                w = (T - Ts[i]) / (Ts[i+1] - Ts[i])
                params1 = surface_params[expiries[i]]['params']
                params2 = surface_params[expiries[i+1]]['params']

                iv1 = svi_implied_vol(k, Ts[i], *params1)
                iv2 = svi_implied_vol(k, Ts[i+1], *params2)

                var1 = iv1**2 * Ts[i]
                var2 = iv2**2 * Ts[i+1]
                var_interp = (1-w) * var1 + w * var2

                return np.sqrt(var_interp / T)

    return np.nan


def create_surface_chart(df, surface_params, spot):
    """Create 3D surface plotly chart"""
    moneyness_range = np.linspace(0.7, 1.3, 50)

    expiries = sorted(surface_params.keys(), key=lambda x: surface_params[x]['DTE'])
    dte_values = [surface_params[e]['DTE'] for e in expiries]
    dte_range = np.linspace(min(dte_values), max(dte_values), 30)

    M, D = np.meshgrid(moneyness_range, dte_range)
    IV_surface = np.zeros_like(M)

    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            K = M[i, j] * spot
            T = D[i, j] / 365.0
            IV_surface[i, j] = interpolate_surface(K, T, spot, surface_params)

    IV_surface = np.nan_to_num(IV_surface, nan=np.nanmean(IV_surface))

    fig = go.Figure()

    fig.add_trace(go.Surface(
        x=M, y=D, z=IV_surface * 100,
        colorscale='Viridis',
        opacity=0.9,
        showscale=True,
        colorbar=dict(title='IV (%)')
    ))

    fig.update_layout(
        scene=dict(
            xaxis_title='Moneyness (K/S)',
            yaxis_title='Days to Expiry',
            zaxis_title='Implied Volatility (%)',
            camera=dict(eye=dict(x=1.5, y=-1.5, z=0.8))
        ),
        margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor='black',
        plot_bgcolor='black',
        font=dict(color='white')
    )

    return json.loads(plotly.utils.PlotlyJSONEncoder().encode(fig))


def create_skew_chart(df, surface_params, spot):
    """Create volatility skew chart"""
    fit_df = filter_options(df)
    expiries = sorted(surface_params.keys(), key=lambda x: surface_params[x]['DTE'])[:6]

    fig = go.Figure()

    colors = ['#861F41', '#a62d52', '#c53d64', '#e14d76', '#ff6b9d', '#ff8bb5']

    for idx, exp in enumerate(expiries):
        exp_data = fit_df[fit_df['expiration'] == exp]
        params = surface_params[exp]['params']
        T = surface_params[exp]['T']
        dte = surface_params[exp]['DTE']

        k_range = np.linspace(exp_data['log_moneyness'].min() - 0.1,
                             exp_data['log_moneyness'].max() + 0.1, 100)
        strike_range = spot * np.exp(k_range)
        iv_fit = svi_implied_vol(k_range, T, *params)

        color = colors[idx % len(colors)]

        fig.add_trace(go.Scatter(
            x=strike_range,
            y=iv_fit * 100,
            mode='lines',
            name=f'{exp} ({dte}d)',
            line=dict(color=color, width=2)
        ))

    fig.update_layout(
        xaxis_title='Strike',
        yaxis_title='Implied Volatility (%)',
        paper_bgcolor='black',
        plot_bgcolor='#1a1a1a',
        font=dict(color='white'),
        margin=dict(l=50, r=50, t=20, b=50),
        legend=dict(
            bgcolor='rgba(0,0,0,0.5)',
            bordercolor='#861F41',
            borderwidth=1
        ),
        xaxis=dict(gridcolor='#333', zerolinecolor='#333'),
        yaxis=dict(gridcolor='#333', zerolinecolor='#333')
    )

    return json.loads(plotly.utils.PlotlyJSONEncoder().encode(fig))


def create_term_structure_chart(surface_params, spot):
    """Create term structure chart"""
    expiries = sorted(surface_params.keys(), key=lambda x: surface_params[x]['DTE'])

    atm_ivs = []
    dtes = []

    for exp in expiries:
        params = surface_params[exp]['params']
        T = surface_params[exp]['T']
        dte = surface_params[exp]['DTE']

        atm_iv = svi_implied_vol(0, T, *params)
        atm_ivs.append(atm_iv * 100)
        dtes.append(dte)

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=dtes, y=atm_ivs,
        mode='lines+markers',
        line=dict(color='#861F41', width=3),
        marker=dict(size=8, color='white', line=dict(color='#861F41', width=2))
    ))

    fig.update_layout(
        xaxis_title='Days to Expiry',
        yaxis_title='ATM Implied Volatility (%)',
        paper_bgcolor='black',
        plot_bgcolor='#1a1a1a',
        font=dict(color='white'),
        margin=dict(l=50, r=50, t=20, b=50),
        xaxis=dict(gridcolor='#333', zerolinecolor='#333'),
        yaxis=dict(gridcolor='#333', zerolinecolor='#333')
    )

    return json.loads(plotly.utils.PlotlyJSONEncoder().encode(fig))


def detect_mispricings(df, surface_params, spot, threshold_vols=1.0):
    """Detect mispriced options"""
    fit_df = filter_options(df)

    if len(fit_df) == 0 or not surface_params:
        return []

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

        iv_spread = market_iv - model_iv

        ba_spread = row['spread'] / row['mid'] * market_iv if row['mid'] > 0 else 0.01
        threshold = max(threshold_vols / 100, ba_spread)

        is_mispriced = abs(iv_spread) > threshold

        if is_mispriced:
            results.append({
                'expiration': exp,
                'dte': int(row['DTE']),
                'strike': float(row['strike']),
                'type': row['optionType'],
                'market_iv': float(market_iv * 100),
                'model_iv': float(model_iv * 100),
                'spread': float(iv_spread * 100),
                'signal': 'CHEAP' if iv_spread < 0 else 'RICH',
                'bid': float(row['bid']),
                'ask': float(row['ask']),
                'volume': int(row['volume']) if pd.notna(row['volume']) else 0,
                'oi': int(row['OI']) if pd.notna(row['OI']) else 0
            })

    # Sort by absolute spread
    results.sort(key=lambda x: abs(x['spread']), reverse=True)

    return results[:20]  # Return top 20


def calculate_metrics(df, surface_params, spot):
    """Calculate summary metrics"""
    if not surface_params:
        return {}

    expiries = sorted(surface_params.keys(), key=lambda x: surface_params[x]['DTE'])

    first_exp = expiries[0]
    T1 = surface_params[first_exp]['T']
    params1 = surface_params[first_exp]['params']
    atm_iv_front = svi_implied_vol(0, T1, *params1)

    iv_25d_put = svi_implied_vol(np.log(0.9), T1, *params1)
    iv_25d_call = svi_implied_vol(np.log(1.1), T1, *params1)
    skew_25d = (iv_25d_put - iv_25d_call) * 100

    if len(expiries) >= 2:
        last_exp = expiries[-1]
        T2 = surface_params[last_exp]['T']
        params2 = surface_params[last_exp]['params']
        atm_iv_back = svi_implied_vol(0, T2, *params2)
        term_slope = (atm_iv_back - atm_iv_front) / (T2 - T1) * 100
    else:
        atm_iv_back = atm_iv_front
        term_slope = 0

    if atm_iv_front < 0.20:
        vol_regime = "LOW"
    elif atm_iv_front < 0.35:
        vol_regime = "NORMAL"
    elif atm_iv_front < 0.50:
        vol_regime = "ELEVATED"
    else:
        vol_regime = "HIGH"

    return {
        'spot_price': float(spot),
        'total_options': int(len(df)),
        'num_expiries': len(expiries),
        'front_month_atm_iv': float(atm_iv_front * 100),
        'front_expiry': first_exp,
        'front_dte': int(surface_params[first_exp]['DTE']),
        'skew_25d': float(skew_25d),
        'term_slope': float(term_slope),
        'vol_regime': vol_regime
    }


@app.route('/api/analyze', methods=['POST'])
def analyze():
    """Main API endpoint for volatility analysis"""
    try:
        data = request.get_json()
        ticker = data.get('ticker', '').upper().strip()

        if not ticker:
            return jsonify({'error': 'Ticker symbol is required'}), 400

        # Fetch data
        df, spot, expirations = get_option_chain(ticker)

        # Calibrate surface
        surface_params, fit_qualities = calibrate_surface(df)

        if not surface_params:
            return jsonify({'error': 'Failed to calibrate volatility surface'}), 500

        # Create charts
        surface_chart = create_surface_chart(df, surface_params, spot)
        skew_chart = create_skew_chart(df, surface_params, spot)
        term_chart = create_term_structure_chart(surface_params, spot)

        # Detect mispricings
        mispricings = detect_mispricings(df, surface_params, spot)

        # Calculate metrics
        metrics = calculate_metrics(df, surface_params, spot)

        return jsonify({
            'ticker': ticker,
            'charts': {
                'surface': surface_chart,
                'skew': skew_chart,
                'term_structure': term_chart
            },
            'mispricings': mispricings,
            'metrics': metrics,
            'fit_qualities': fit_qualities
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok'})


if __name__ == '__main__':
    app.run(debug=True, port=5000)

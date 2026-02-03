#!/usr/bin/env python
"""Analyze Feb 20 19.0 put trade"""
import sys
sys.path.insert(0, 'src')

from ung_vol_surface import get_ung_option_chain, calibrate_full_surface, interpolate_surface

# Get data and calibrate surface
df, spot, _ = get_ung_option_chain()
surface_params, _ = calibrate_full_surface(df, min_volume=0, min_oi=0, max_last_trade_age_days=None)

# Get model IV for 19.0 put on Feb 20
K = 19.0
T = 17 / 365.0

model_iv = interpolate_surface(K, T, spot, surface_params)

print('=' * 60)
print('MODEL vs MARKET COMPARISON')
print('=' * 60)
print()
print(f'SVI MODEL IV: {model_iv*100:.1f}%')
print(f'MARKET IV (mid): 151.7%')
print()
print(f'OVERPRICING: {(151.7 - model_iv*100):.1f} vol points ({(151.7/model_iv/100 - 1)*100:.1f}%)')
print()
print('=' * 60)
print('WHY SELL THIS PUT?')
print('=' * 60)
print()
print('1. INTRINSIC VALUE: $6.30')
print('   - This is guaranteed (locked in)')
print(f'   - Put is already ${(19.0 - spot):.2f} in-the-money')
print()
print('2. TIME VALUE: $0.22 (at mid)')
print('   - Market is paying $0.22 for just 17 days of time')
print(f'   - That is {(0.22/6.53*100):.1f}% of total premium')
print()
print('3. IMPLIED VOL OVERPRICED:')
print('   - Market IV: 151.7%')
print(f'   - Model IV: {model_iv*100:.1f}%')
print(f'   - Market is pricing in {((151.7/100)**2 / (model_iv**2) - 1)*100:.1f}% MORE variance than model')
print()
print('4. THETA DECAY:')
print(f'   - $0.22 time value / 17 days = ${0.22/17:.3f} per day')
print('   - If stock stays flat, you collect ~$0.013/day')
print()
print('5. EXECUTION:')
print('   - Sell at BID: $6.35 (IV = 117.2%)')
print(f'   - Even at the BID, IV is {117.2 - model_iv*100:.1f} pts above model!')
print('   - Tight 5.4% spread = easy to execute')
print('   - OI: 111 = liquid enough to get filled')
print()
print('=' * 60)
print('THE TRADE:')
print('=' * 60)
print('SELL Feb 20 19.0 PUT @ $6.35 bid')
print()
print('You receive: $635 per contract')
print('Max profit: $635 (if UNG > $19 at expiry)')
print('Breakeven: $12.65 (= $19 - $6.35)')
print()
print(f'EDGE: Market is overpricing this by ~{(151.7 - model_iv*100):.0f} vol points')
print('=' * 60)

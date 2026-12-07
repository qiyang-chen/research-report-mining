"""Funded monthly research books with drift-aware trades and cash interest."""
import numpy as np

from .volatility import excess_metrics


def monthly_book(returns, rf, weights, *, trade_bps, borrow_bps):
    r, riskfree, w = (np.asarray(x, dtype=float) for x in (returns, rf, weights))
    if (r.ndim != 2 or r.shape != w.shape or riskfree.shape != (len(r),) or len(r) < 2
            or not all(np.isfinite(x).all() for x in (r, riskfree, w)) or (r <= -1).any() or (riskfree <= -1).any()
            or np.max(np.abs(w.sum(axis=1))) > 1e-10 or np.max(np.abs(w).sum(axis=1)) > 1+1e-10
            or not np.isfinite([trade_bps, borrow_bps]).all() or min(trade_bps, borrow_bps) < 0):
        raise ValueError('Invalid complete monthly neutral gross<=1 research book or costs.')
    capital, cash = 1.0, 1.0
    positions = np.zeros(r.shape[1])
    rows = []
    for t in range(len(r)):
        begin = capital
        desired = w[t]*begin
        trades = float(np.abs(desired-positions).sum())
        fee = trades*trade_bps/10000
        cash -= float((desired-positions).sum()) + fee
        if cash < -1e-10:
            raise ValueError('Unexpected borrowing of cash in a funded neutral gross-one book.')
        interest = cash*riskfree[t]
        borrow = float(-np.minimum(desired, 0).sum())*borrow_bps/10000/12
        positions = desired*(1+r[t])
        cash += interest-borrow
        exit_fee = 0.0
        if t == len(r)-1:
            exit_notional = float(np.abs(positions).sum())
            exit_fee = exit_notional*trade_bps/10000
            trades += exit_notional
            cash += float(positions.sum())-exit_fee
            positions[:] = 0
        capital = cash+float(positions.sum())
        total = capital/begin-1
        rows.append({'total_return': float(total), 'excess_return': float(total-riskfree[t]),
                     'nav': float(capital), 'traded_notional_over_start_nav': trades/begin,
                     'trade_cost_over_start_nav': (fee+exit_fee)/begin,
                     'borrow_cost_over_start_nav': borrow/begin,
                     'gross_target': float(np.abs(w[t]).sum())})
        if capital <= 0 or not np.isfinite(capital):
            return {'status': 'bankrupt', 'periods': rows, 'metrics': None}
    excess = np.asarray([row['excess_return'] for row in rows])
    nav = np.r_[1, [row['nav'] for row in rows]]
    metrics = excess_metrics(excess)
    metrics.update({'final_nav': float(capital), 'max_drawdown': float(np.min(nav/np.maximum.accumulate(nav)-1)),
                    'mean_monthly_traded_notional': float(np.mean([row['traded_notional_over_start_nav'] for row in rows]))})
    return {'status': 'complete_research_proxy', 'metrics': metrics, 'periods': rows}

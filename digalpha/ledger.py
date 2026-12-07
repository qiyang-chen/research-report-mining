"""Vectorized daily cash/position accounting for a fixed family of monthly targets."""

import numpy as np

from .metrics import return_metrics


class BookFailure(ValueError):
    """Terminal outcome of one book, carrying evidence rather than fake metrics."""
    def __init__(self, name, date, nav, periods):
        super().__init__(f"Research book {name} is bankrupt/nonfinite on {date}: NAV={nav:.8g}")
        self.name = name
        self.evidence = {'date': date, 'terminal_nav': float(nav) if np.isfinite(nav) else None,
                         'reason': 'bankruptcy' if np.isfinite(nav) else 'nonfinite_accounting',
                         'completed_periods_before_failure': len(periods)}
        self.periods = list(periods)


def simulate_book_family(panel, risk_free, entries, targets, **kwargs):
    """Retain terminal failures; restart only other books with unchanged inputs/rules."""
    remaining, failures = dict(targets), {}
    while remaining:
        try:
            result = simulate_monthly_books(panel, risk_free, entries, remaining, **kwargs)
            break
        except BookFailure as exc:
            failures[exc.name] = {'metrics': None, 'periods': exc.periods,
                                  'status': 'failed_' + exc.evidence['reason'], 'failure': exc.evidence}
            del remaining[exc.name]
    else:
        result = {}
    return {name: failures[name] if name in failures else result[name] for name in targets}


def simulate_monthly_books(panel, risk_free, entries, targets, *, cost_bps=10.0,
                           borrow_bps_annual=100.0, financing_spread_bps_annual=50.0):
    """Execute close targets after signal day, hold shares until the next entry.

    Entries are supplied explicitly by the study's calendar. A target is in units
    of pre-trade NAV; fees reduce cash, so post-cost gross can exceed target gross.
    All books share daily input returns but retain separate drifting cash/holdings.
    """
    panel.validate()
    if not risk_free.index.equals(panel.close.index) or not np.isfinite(risk_free.to_numpy()).all() or (risk_free <= -1).any():
        raise ValueError("Complete aligned daily risk-free returns are required.")
    entries = np.asarray(entries)
    if entries.ndim != 1 or entries.dtype.kind not in 'iu' or len(entries) < 2 or entries[0] < 1 or entries[-1] >= len(panel.close) or (np.diff(entries) <= 0).any():
        raise ValueError("Need ordered entry/exit positions within the price panel.")
    if not targets or len(targets) > 32:
        raise ValueError("Use 1..32 fixed books.")
    for value in (cost_bps, borrow_bps_annual, financing_spread_bps_annual):
        if not np.isfinite(value) or value < 0:
            raise ValueError("Ledger costs must be finite and nonnegative.")
    names = list(targets)
    desired = np.asarray([targets[name] for name in names], dtype=float)
    if desired.shape != (len(names), len(entries) - 1, len(panel.close.columns)) or not np.isfinite(desired).all():
        raise ValueError("Each target path must have one finite vector per holding period.")
    if desired.nbytes > 64 * 1024**2:
        raise ValueError("Target path exceeds the 64 MiB research limit.")
    returns = panel.returns.to_numpy()
    rf = risk_free.to_numpy(dtype=float)
    cash, holdings = np.ones(len(names)), np.zeros((len(names), len(panel.close.columns)))
    peak, maximum_dd = np.ones(len(names)), np.zeros(len(names))
    maximum_drift_gross = np.zeros(len(names))
    output = {name: [] for name in names}
    current_date = str(panel.close.index[entries[0]].date())

    def mark_risk():
        nonlocal peak, maximum_dd, maximum_drift_gross
        nav = cash + holdings.sum(axis=1)
        if not np.isfinite(nav).all() or (nav <= 0).any():
            j = int(np.flatnonzero((nav <= 0) | ~np.isfinite(nav))[0])
            raise BookFailure(names[j], current_date, nav[j], output[names[j]])
        peak = np.maximum(peak, nav)
        maximum_dd = np.minimum(maximum_dd, nav / peak - 1)
        maximum_drift_gross = np.maximum(maximum_drift_gross, np.abs(holdings).sum(axis=1) / nav)
        return nav

    for period, (entry, exit_) in enumerate(zip(entries[:-1], entries[1:])):
        current_date = str(panel.close.index[entry].date())
        start_nav = mark_risk()
        target = start_nav[:, None] * desired[:, period]
        held_any = (target != 0).any(axis=0)
        if not panel.eligible.iloc[entry].to_numpy()[held_any].all() or not np.isfinite(panel.close.iloc[entry].to_numpy()[held_any]).all():
            raise ValueError("Selected position is unavailable/ineligible at the execution close.")
        trade = target - holdings
        turnover = np.abs(trade).sum(axis=1)
        fees = turnover * cost_bps / 10000
        cash -= trade.sum(axis=1) + fees
        holdings = target.copy()
        market_pnl, cash_interest = np.zeros(len(names)), np.zeros(len(names))
        borrow, financing = np.zeros(len(names)), np.zeros(len(names))
        mark_risk()
        rf_growth = 1.0
        for t in range(entry + 1, exit_ + 1):
            current_date = str(panel.close.index[t].date())
            held = holdings != 0
            if not np.isfinite(returns[t, held.any(axis=0)]).all():
                raise ValueError("A held position lacks a daily total return; no forward fill or dropped holding.")
            day_returns = np.where(held, returns[t], 0.0)
            year_fraction = (panel.close.index[t] - panel.close.index[t - 1]).days / 365
            interest = cash * rf[t]
            extra_financing = np.maximum(-cash, 0) * financing_spread_bps_annual / 10000 * year_fraction
            stock_borrow = -np.minimum(holdings, 0).sum(axis=1) * borrow_bps_annual / 10000 * year_fraction
            pnl = holdings * day_returns
            holdings += pnl
            cash += interest - extra_financing - stock_borrow
            market_pnl += pnl.sum(axis=1)
            cash_interest += interest
            borrow += stock_borrow
            financing += extra_financing
            rf_growth *= 1 + rf[t]
            mark_risk()
        if period == len(entries) - 2:
            liquidation = np.abs(holdings).sum(axis=1)
            liquidation_fee = liquidation * cost_bps / 10000
            cash += holdings.sum(axis=1) - liquidation_fee
            holdings[:] = 0
            turnover += liquidation
            fees += liquidation_fee
        end_nav = mark_risk()
        net = end_nav / start_nav - 1
        explained = (market_pnl + cash_interest - borrow - financing - fees) / start_nav
        if not np.allclose(net, explained, rtol=1e-9, atol=1e-11):
            raise RuntimeError("Daily ledger failed its cash/position P&L identity.")
        market_return = float(panel.market_close.iloc[exit_] / panel.market_close.iloc[entry] - 1)
        for j, name in enumerate(names):
            output[name].append({"entry_date": str(panel.close.index[entry].date()),
                                 "exit_date": str(panel.close.index[exit_].date()),
                                 "net_return": float(net[j]), "excess_return": float(net[j] - (rf_growth - 1)),
                                 "risk_free_return": float(rf_growth - 1), "market_return": market_return,
                                 "turnover": float(turnover[j] / start_nav[j]),
                                 "transaction_cost": float(fees[j] / start_nav[j]),
                                 "stock_borrow_cost": float(borrow[j] / start_nav[j]),
                                 "financing_spread_cost": float(financing[j] / start_nav[j]),
                                 "cash_interest": float(cash_interest[j] / start_nav[j]),
                                 "asset_pnl": float(market_pnl[j] / start_nav[j]),
                                 "target_gross": float(np.abs(desired[j, period]).sum()),
                                 "target_net": float(desired[j, period].sum()), "ending_nav": float(end_nav[j])})
    result = {}
    for j, name in enumerate(names):
        periods = output[name]
        net = np.array([p['net_return'] for p in periods])
        excess = np.array([p['excess_return'] for p in periods])
        market_excess = np.array([p['market_return'] - p['risk_free_return'] for p in periods])
        metrics = return_metrics(net, 12)
        metrics['sharpe_net_zero_rf'] = metrics.pop('sharpe_zero_rf')
        excess_sd = excess.std(ddof=1) if len(excess) > 1 else 0
        market_var = market_excess.var(ddof=1) if len(excess) > 1 else 0
        realized_beta = float(np.cov(excess, market_excess, ddof=1)[0, 1] / market_var) if market_var > 1e-15 else None
        metrics.update({'sharpe_excess': float(excess.mean() / excess_sd * np.sqrt(12)) if excess_sd > 1e-12 else None,
                        'realized_market_beta': realized_beta,
                        'descriptive_annual_market_alpha': float((excess.mean() - realized_beta * market_excess.mean()) * 12) if realized_beta is not None else None,
                        'daily_close_max_drawdown': float(maximum_dd[j]),
                        'maximum_drifting_gross': float(maximum_drift_gross[j]),
                        'mean_turnover': float(np.mean([p['turnover'] for p in periods]))})
        result[name] = {'metrics': metrics, 'periods': periods}
    return result

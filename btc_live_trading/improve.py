from __future__ import annotations

import itertools

import numpy as np

from .engine import Engine
from .gates import TrialLedger, probability_of_backtest_overfitting, promotion_gates


def run_backtest(strategy_factory, feed_factory, starting_btc=1.0):
    engine = Engine(strategy_factory(), starting_btc=starting_btc)
    result = engine.run(feed_factory())
    curve = np.array([e for _, e in engine.portfolio.equity_curve], dtype=float)
    result["equity_curve"] = curve
    result["returns"] = np.diff(curve) / curve[:-1] if len(curve) > 1 else np.array([])
    return result


def parameter_sweep(strategy_factory, feed_factory, param_grid, ledger_path="trials.csv"):
    ledger = TrialLedger(ledger_path)
    keys = list(param_grid)
    results = []
    returns_matrix = []
    for values in itertools.product(*(param_grid[k] for k in keys)):
        params = dict(zip(keys, values))
        result = run_backtest(lambda p=params: strategy_factory(**p), feed_factory)
        ledger.log(strategy_factory.__name__, params, result)
        results.append({"params": params, "result": result})
        returns_matrix.append(result["returns"])
    min_len = min(len(r) for r in returns_matrix) if returns_matrix else 0
    pbo = None
    if min_len > 50 and len(returns_matrix) >= 2:
        matrix = np.column_stack([r[:min_len] for r in returns_matrix])
        pbo = probability_of_backtest_overfitting(matrix, n_blocks=8)
    for entry in results:
        entry["gates"] = promotion_gates(entry["result"], n_trials=ledger.count,
                                         n_obs=max(min_len, 2), pbo=pbo)
    results.sort(key=lambda e: e["result"].get("sharpe", -np.inf), reverse=True)
    return results


def stability_check(best_params, strategy_factory, feed_factory, perturbations=(0.8, 0.9, 1.1, 1.2)):
    base = run_backtest(lambda: strategy_factory(**best_params), feed_factory)
    base_sharpe = base.get("sharpe", float("nan"))
    outcomes = {}
    for key, value in best_params.items():
        if not isinstance(value, (int, float)):
            continue
        for factor in perturbations:
            perturbed = dict(best_params)
            perturbed[key] = value * factor
            res = run_backtest(lambda p=perturbed: strategy_factory(**p), feed_factory)
            outcomes[(key, factor)] = res.get("sharpe", float("nan"))
    ratios = [v / base_sharpe for v in outcomes.values() if np.isfinite(v) and np.isfinite(base_sharpe) and base_sharpe > 0]
    return {"base_sharpe": base_sharpe, "perturbations": outcomes,
            "median_ratio": float(np.median(ratios)) if ratios else float("nan")}

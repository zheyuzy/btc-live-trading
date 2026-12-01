from __future__ import annotations

import csv
import itertools
import os

import numpy as np
from scipy.stats import norm


def deflated_sharpe_ratio(sharpe, n_trials, n_obs, skew=0.0, kurtosis=3.0):
    if n_trials < 1 or n_obs < 2:
        raise ValueError("n_trials >= 1 and n_obs >= 2 required")
    euler_gamma = 0.5772156649
    sr_std = np.sqrt((1 - skew * sharpe + (kurtosis - 1) / 4 * sharpe**2) / (n_obs - 1))
    if n_trials == 1:
        expected_max = 0.0
    else:
        expected_max = sr_std * ((1 - euler_gamma) * norm.ppf(1 - 1.0 / n_trials)
                                 + euler_gamma * norm.ppf(1 - 1.0 / (n_trials * np.e)))
    if sr_std == 0:
        return float("nan")
    return float(norm.cdf((sharpe - expected_max) / sr_std))


def probability_of_backtest_overfitting(returns_matrix, n_blocks=8):
    R = np.asarray(returns_matrix, dtype=float)
    if R.ndim != 2 or R.shape[1] < 2:
        raise ValueError("returns_matrix must be 2D with at least 2 strategies")
    blocks = np.array_split(np.arange(R.shape[0]), n_blocks)
    lambdas = []
    for in_blocks in itertools.combinations(range(n_blocks), n_blocks // 2):
        out_blocks = [b for b in range(n_blocks) if b not in in_blocks]
        is_idx = np.concatenate([blocks[b] for b in in_blocks])
        oos_idx = np.concatenate([blocks[b] for b in out_blocks])

        def sharpe(idx):
            sub = R[idx]
            std = sub.std(axis=0, ddof=1)
            return np.where(std > 0, sub.mean(axis=0) / np.where(std > 0, std, 1), -np.inf)

        best = int(np.argmax(sharpe(is_idx)))
        oos_sr = sharpe(oos_idx)
        rank = float((oos_sr < oos_sr[best]).sum() + 1)
        omega = rank / (R.shape[1] + 1)
        lambdas.append(np.log(omega / (1 - omega)))
    return float((np.array(lambdas) < 0).mean())


class TrialLedger:
    def __init__(self, path="trials.csv"):
        self.path = path
        self.count = 0
        if os.path.exists(path):
            with open(path) as f:
                self.count = max(0, sum(1 for _ in f) - 1)

    def log(self, strategy, params, result):
        new_file = not os.path.exists(self.path)
        with open(self.path, "a", newline="") as f:
            writer = csv.writer(f)
            if new_file:
                writer.writerow(["strategy", "params", "sharpe", "total_return", "max_drawdown", "n_fills"])
            writer.writerow([strategy, str(params), result.get("sharpe"), result.get("total_return"),
                             result.get("max_drawdown"), result.get("n_fills")])
        self.count += 1
        return self.count


def promotion_gates(result, n_trials, n_obs, pbo=None, min_dsr=0.95, max_pbo=0.15):
    gates = {}
    sharpe_per_obs = result["sharpe"] / np.sqrt(365 * 24) if np.isfinite(result.get("sharpe", np.nan)) else float("nan")
    gates["dsr"] = deflated_sharpe_ratio(sharpe_per_obs, n_trials, n_obs)
    gates["dsr_pass"] = bool(gates["dsr"] > min_dsr)
    gates["pbo"] = pbo
    gates["pbo_pass"] = bool(pbo is not None and pbo < max_pbo)
    gates["positive_return"] = bool(result.get("total_return", 0) > 0)
    gates["promote"] = bool(gates["dsr_pass"] and gates["pbo_pass"] and gates["positive_return"])
    return gates

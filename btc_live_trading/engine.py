from __future__ import annotations

import numpy as np

from .broker import Portfolio, SimBroker
from .events import Bar, FundingEvent
from .risk import RiskGate


class Engine:
    def __init__(self, strategy, broker=None, risk=None, starting_btc=1.0, instrument="BTC-PERPETUAL"):
        self.strategy = strategy
        self.broker = broker or SimBroker()
        self.risk = risk or RiskGate(starting_equity=starting_btc)
        self.portfolio = Portfolio(starting_btc)
        self.instrument = instrument
        self.mark_prices = {}

    def run(self, feed):
        for event in feed.stream():
            if isinstance(event, FundingEvent):
                self.portfolio.apply_funding(event)
                intents = self.strategy.on_funding(event, self.portfolio)
                self._dispatch(intents)
            elif isinstance(event, Bar):
                for fill in self.broker.execute_at_bar(event):
                    self.portfolio.apply_fill(fill)
                self.mark_prices[self.instrument] = event.close
                equity = self.portfolio.equity(self.mark_prices)
                self.portfolio.equity_curve.append((event.timestamp, equity))
                if not self.risk.check_equity(equity):
                    self._dispatch([type("I", (), {"instrument": self.instrument, "target_contracts": 0.0, "reason": "kill"})()])
                    continue
                intents = self.strategy.on_bar(event, self.portfolio)
                self._dispatch(intents)
        return self.results()

    def _dispatch(self, intents):
        for intent in self.risk.filter_intents(intents, self.portfolio):
            self.broker.submit(intent, self.portfolio.position(intent.instrument))

    def results(self):
        curve = np.array([e for _, e in self.portfolio.equity_curve], dtype=float)
        if len(curve) < 2:
            return {"final_equity": float(curve[-1]) if len(curve) else self.portfolio.cash_btc,
                    "sharpe": float("nan"), "max_drawdown": 0.0, "n_fills": len(self.portfolio.fills)}
        rets = np.diff(curve) / curve[:-1]
        sharpe = float(rets.mean() / rets.std(ddof=1) * np.sqrt(365 * 24)) if rets.std(ddof=1) > 0 else float("nan")
        peak = np.maximum.accumulate(curve)
        max_dd = float(np.max(1 - curve / peak))
        return {
            "final_equity": float(curve[-1]),
            "total_return": float(curve[-1] / curve[0] - 1),
            "sharpe": sharpe,
            "max_drawdown": max_dd,
            "n_fills": len(self.portfolio.fills),
            "killed": self.risk.killed,
            "kill_reason": self.risk.kill_reason,
        }

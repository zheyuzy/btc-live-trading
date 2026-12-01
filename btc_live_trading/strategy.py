from __future__ import annotations

from collections import deque

import numpy as np

from .events import Bar, FundingEvent, Intent


class Strategy:
    name = "base"

    def on_bar(self, bar: Bar, portfolio) -> list[Intent]:
        return []

    def on_funding(self, event: FundingEvent, portfolio) -> list[Intent]:
        return []


class TrendVolTarget(Strategy):
    name = "trend_vol_target"

    def __init__(self, lookback=50, target_vol=0.20, max_contracts=100.0, instrument="BTC-PERPETUAL"):
        self.lookback = lookback
        self.target_vol = target_vol
        self.max_contracts = max_contracts
        self.instrument = instrument
        self.closes = deque(maxlen=lookback + 1)

    def on_bar(self, bar, portfolio):
        self.closes.append(bar.close)
        if len(self.closes) < self.lookback:
            return []
        closes = np.array(self.closes)
        trend = closes[-1] / closes[0] - 1
        rets = np.diff(np.log(closes))
        vol = rets.std(ddof=1) * np.sqrt(365 * 24) if len(rets) > 1 else 0.0
        if vol <= 0:
            return []
        scale = min(self.target_vol / vol, 1.0)
        direction = 1.0 if trend > 0 else -1.0
        target = direction * scale * self.max_contracts
        return [Intent(self.instrument, float(target), reason=f"trend={trend:.3f} vol={vol:.2f}")]


class FundingCarry(Strategy):
    name = "funding_carry"

    def __init__(self, entry_rate=0.0001, exit_rate=0.0, contracts=50.0, instrument="BTC-PERPETUAL"):
        self.entry_rate = entry_rate
        self.exit_rate = exit_rate
        self.contracts = contracts
        self.instrument = instrument
        self.active = False

    def on_funding(self, event, portfolio):
        if not self.active and event.rate_8h > self.entry_rate:
            self.active = True
            return [Intent(self.instrument, -self.contracts, reason=f"funding={event.rate_8h:.5f}")]
        if self.active and event.rate_8h < self.exit_rate:
            self.active = False
            return [Intent(self.instrument, 0.0, reason=f"funding flip {event.rate_8h:.5f}")]
        return []


class VRPShortVol(Strategy):
    name = "vrp_short_vol"

    def __init__(self, vrp_threshold=0.0, contracts=30.0, instrument="BTC-PERPETUAL"):
        self.vrp_threshold = vrp_threshold
        self.contracts = contracts
        self.instrument = instrument

    def signal(self, implied_var, realized_var):
        vrp = implied_var - realized_var
        if vrp > self.vrp_threshold:
            return [Intent(self.instrument, -self.contracts, reason=f"vrp={vrp:.4f}")]
        return [Intent(self.instrument, 0.0, reason=f"vrp={vrp:.4f}")]

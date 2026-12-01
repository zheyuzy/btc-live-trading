from __future__ import annotations

import pandas as pd

from .deribit import get_funding_rate_history, get_ohlcv
from .events import Bar, FundingEvent


def bars_from_ohlcv(df: pd.DataFrame):
    return [Bar(row.timestamp, float(row.open), float(row.high), float(row.low), float(row.close), float(row.volume))
            for row in df.itertuples()]


def funding_from_history(df: pd.DataFrame):
    if df.empty:
        return []
    return [FundingEvent(row.timestamp, float(row.interest_8h), float(row.index_price)) for row in df.itertuples()]


class ReplayFeed:
    def __init__(self, bars, funding_events=None):
        self.bars = list(bars)
        self.funding = sorted(funding_events or [], key=lambda f: f.timestamp)

    def stream(self):
        fi = 0
        for bar in self.bars:
            while fi < len(self.funding) and self.funding[fi].timestamp <= bar.timestamp:
                yield self.funding[fi]
                fi += 1
            yield bar
        while fi < len(self.funding):
            yield self.funding[fi]
            fi += 1


class LiveFeed:
    def __init__(self, instrument="BTC-PERPETUAL", resolution=60):
        self.instrument = instrument
        self.resolution = resolution
        self._seen = set()

    def poll_new_bars(self):
        df = get_ohlcv(self.instrument, resolution=self.resolution)
        bars = bars_from_ohlcv(df)
        fresh = [b for b in bars if b.timestamp not in self._seen]
        self._seen.update(b.timestamp for b in fresh)
        return fresh

    def poll_funding(self):
        return funding_from_history(get_funding_rate_history(self.instrument))


def load_replay(instrument="BTC-PERPETUAL", resolution=60, days=365):
    import time

    end_ms = int(time.time() * 1000)
    start_ms = end_ms - days * 24 * 3600 * 1000
    ohlcv = get_ohlcv(instrument, resolution=resolution, start_ms=start_ms, end_ms=end_ms)
    funding = get_funding_rate_history(instrument, start_ms=start_ms, end_ms=end_ms)
    return ReplayFeed(bars_from_ohlcv(ohlcv), funding_from_history(funding))

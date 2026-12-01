from __future__ import annotations

from .events import Fill, funding_cashflow_btc, inverse_pnl_btc


class Portfolio:
    def __init__(self, starting_btc=1.0):
        self.cash_btc = starting_btc
        self.positions = {}
        self.entry_price = {}
        self.fills = []
        self.equity_curve = []

    def position(self, instrument):
        return self.positions.get(instrument, 0.0)

    def apply_fill(self, fill: Fill):
        current = self.position(fill.instrument)
        new = current + fill.contracts
        if current != 0 and (new == 0 or (new > 0) != (current > 0)):
            closing = current if abs(fill.contracts) >= abs(current) else -fill.contracts
            pnl = inverse_pnl_btc(closing, self.entry_price[fill.instrument], fill.price)
            self.cash_btc += pnl
        if new == 0:
            self.positions.pop(fill.instrument, None)
            self.entry_price.pop(fill.instrument, None)
        else:
            if current == 0 or (new > 0) != (current > 0):
                self.entry_price[fill.instrument] = fill.price
            elif abs(new) > abs(current):
                old = self.entry_price[fill.instrument]
                self.entry_price[fill.instrument] = (old * abs(current) + fill.price * abs(fill.contracts)) / abs(new)
            self.positions[fill.instrument] = new
        self.cash_btc -= fill.fee_btc
        self.fills.append(fill)

    def apply_funding(self, event):
        for instrument, contracts in list(self.positions.items()):
            self.cash_btc += funding_cashflow_btc(contracts, event.rate_8h, event.index_price)

    def equity(self, mark_prices):
        total = self.cash_btc
        for instrument, contracts in self.positions.items():
            mark = mark_prices.get(instrument)
            if mark:
                total += inverse_pnl_btc(contracts, self.entry_price[instrument], mark)
        return total


class SimBroker:
    def __init__(self, taker_fee=0.0005, spread_bps=2.0):
        self.taker_fee = taker_fee
        self.spread_bps = spread_bps
        self.pending = []

    def submit(self, intent, current_position):
        delta = intent.target_contracts - current_position
        if abs(delta) > 1e-9:
            self.pending.append((intent.instrument, delta))

    def execute_at_bar(self, bar):
        fills = []
        for instrument, delta in self.pending:
            slip = bar.open * self.spread_bps / 10000.0
            price = bar.open + slip if delta > 0 else bar.open - slip
            fee = abs(delta) * 10.0 * self.taker_fee / price
            fills.append(Fill(bar.timestamp, instrument, delta, price, fee))
        self.pending = []
        return fills


class TestnetBroker:
    def __init__(self, api_key=None, api_secret=None):
        self.api_key = api_key
        self.api_secret = api_secret

    def submit(self, intent, current_position):
        raise RuntimeError(
            "TestnetBroker needs Deribit testnet API credentials. "
            "Provide them via the secure vault; never hard-code keys."
        )

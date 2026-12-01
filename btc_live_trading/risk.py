from __future__ import annotations


class RiskGate:
    def __init__(self, max_contracts=200.0, max_drawdown=0.20, starting_equity=1.0):
        self.max_contracts = max_contracts
        self.max_drawdown = max_drawdown
        self.peak_equity = starting_equity
        self.killed = False
        self.kill_reason = ""

    def kill(self, reason):
        self.killed = True
        self.kill_reason = reason

    def check_equity(self, equity):
        self.peak_equity = max(self.peak_equity, equity)
        if self.peak_equity > 0 and equity < self.peak_equity * (1 - self.max_drawdown):
            self.kill(f"max drawdown breached: equity {equity:.4f} vs peak {self.peak_equity:.4f}")
            return False
        return True

    def filter_intents(self, intents, portfolio):
        if self.killed:
            return [i for i in intents if i.target_contracts == 0]
        approved = []
        for intent in intents:
            capped = max(-self.max_contracts, min(self.max_contracts, intent.target_contracts))
            if capped != intent.target_contracts:
                from .events import Intent

                intent = Intent(intent.instrument, capped, intent.reason + " [capped]")
            approved.append(intent)
        return approved

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Bar:
    timestamp: object
    open: float
    high: float
    low: float
    close: float
    volume: float


@dataclass(frozen=True)
class FundingEvent:
    timestamp: object
    rate_8h: float
    index_price: float


@dataclass(frozen=True)
class Intent:
    instrument: str
    target_contracts: float
    reason: str = ""


@dataclass
class Fill:
    timestamp: object
    instrument: str
    contracts: float
    price: float
    fee_btc: float


def inverse_pnl_btc(contracts, entry_price, exit_price, contract_size_usd=10.0):
    return contracts * contract_size_usd * (1.0 / entry_price - 1.0 / exit_price)


def funding_cashflow_btc(contracts, rate_8h, index_price, contract_size_usd=10.0):
    position_usd = contracts * contract_size_usd
    return -(position_usd * rate_8h / index_price)

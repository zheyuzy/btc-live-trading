import numpy as np
import pandas as pd
import pytest

from btc_live_trading.broker import Portfolio, SimBroker, TestnetBroker
from btc_live_trading.engine import Engine
from btc_live_trading.events import Bar, Fill, FundingEvent, Intent, funding_cashflow_btc, inverse_pnl_btc
from btc_live_trading.feed import ReplayFeed
from btc_live_trading.gates import TrialLedger, deflated_sharpe_ratio, promotion_gates
from btc_live_trading.improve import parameter_sweep, run_backtest
from btc_live_trading.risk import RiskGate
from btc_live_trading.strategy import FundingCarry, TrendVolTarget


def _bars(n=300, seed=0, drift=0.001):
    rng = np.random.default_rng(seed)
    close = 60000 * np.exp(np.cumsum(rng.normal(drift, 0.01, n)))
    dates = pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC")
    return [Bar(d, c, c * 1.001, c * 0.999, c, 10.0) for d, c in zip(dates, close)]


def test_inverse_pnl_long_profits_when_price_rises():
    assert inverse_pnl_btc(10, 60000, 66000) > 0
    assert inverse_pnl_btc(-10, 60000, 66000) < 0
    assert inverse_pnl_btc(10, 60000, 60000) == 0.0


def test_funding_long_pays_when_rate_positive():
    assert funding_cashflow_btc(10, 0.0001, 60000) < 0
    assert funding_cashflow_btc(-10, 0.0001, 60000) > 0


def test_fills_happen_next_bar_not_same_bar():
    bars = _bars(10)
    broker = SimBroker()
    broker.submit(Intent("BTC-PERPETUAL", 10.0), 0.0)
    fills = broker.execute_at_bar(bars[5])
    assert len(fills) == 1
    assert fills[0].timestamp == bars[5].timestamp
    assert fills[0].price > bars[5].open


def test_engine_runs_and_reports():
    feed = ReplayFeed(_bars(300))
    engine = Engine(TrendVolTarget(lookback=50))
    result = engine.run(feed)
    assert result["n_fills"] > 0
    assert np.isfinite(result["final_equity"])


def test_funding_carry_enters_short_on_positive_funding():
    bars = _bars(50)
    funding = [FundingEvent(bars[10].timestamp, 0.0005, 60000.0)]
    engine = Engine(FundingCarry(entry_rate=0.0001, contracts=20))
    engine.run(ReplayFeed(bars, funding))
    assert engine.portfolio.position("BTC-PERPETUAL") == -20


def test_risk_gate_caps_and_kills():
    gate = RiskGate(max_contracts=50, max_drawdown=0.1, starting_equity=1.0)
    portfolio = Portfolio(1.0)
    approved = gate.filter_intents([Intent("BTC-PERPETUAL", 500.0)], portfolio)
    assert approved[0].target_contracts == 50
    assert gate.check_equity(0.85) is False
    assert gate.killed
    approved = gate.filter_intents([Intent("BTC-PERPETUAL", 10.0), Intent("BTC-PERPETUAL", 0.0)], portfolio)
    assert len(approved) == 1 and approved[0].target_contracts == 0.0


def test_testnet_broker_refuses_without_keys():
    with pytest.raises(RuntimeError):
        TestnetBroker().submit(Intent("BTC-PERPETUAL", 1.0), 0.0)


def test_dsr_and_gates():
    assert deflated_sharpe_ratio(0.1, 1, 1000) > deflated_sharpe_ratio(0.1, 500, 1000)
    result = {"sharpe": 6.0, "total_return": 0.5}
    gates = promotion_gates(result, n_trials=5, n_obs=5000, pbo=0.05)
    assert gates["promote"] is True
    gates = promotion_gates(result, n_trials=5, n_obs=5000, pbo=0.5)
    assert gates["promote"] is False


def test_sweep_logs_trials_and_ranks(tmp_path):
    ledger = str(tmp_path / "trials.csv")
    feed_factory = lambda: ReplayFeed(_bars(300, seed=3))
    results = parameter_sweep(TrendVolTarget, feed_factory, {"lookback": [30, 50]}, ledger_path=ledger)
    assert len(results) == 2
    assert TrialLedger(ledger).count == 2
    assert "gates" in results[0]

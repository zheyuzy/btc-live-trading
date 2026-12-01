# BTC Live Trading Framework

One event-driven codebase that runs the same strategy logic in backtest, paper and live modes on Deribit BTC perpetuals. Built from the BTC sidekicks in my other quant repos (funding carry, DVOL variance risk premium, trend/vol-targeting).

## Architecture

```
DataFeed (replay or live poll) -> Strategy (pure function) -> RiskGate -> Broker -> Portfolio ledger
```

- **events.py** — immutable `Bar` / `FundingEvent` / `Intent` / `Fill`; inverse-perp PnL and funding cashflow in BTC.
- **feed.py** — `ReplayFeed` for backtests (Deribit chart data + funding history), `LiveFeed` polling the same public endpoints. Identical event types in both modes.
- **strategy.py** — strategies are pure functions of (event, portfolio) returning target-position intents. No network, no wall-clock. Included: `TrendVolTarget`, `FundingCarry`, `VRPShortVol`.
- **broker.py** — `SimBroker` fills at next bar's open plus spread, with taker fees — the same code path for backtest and paper, so results are comparable. `TestnetBroker` is an interface stub that refuses to run without Deribit testnet credentials supplied through a secure vault.
- **risk.py** — `RiskGate`: position caps, max-drawdown kill switch (reduce-only after breach, no auto-resume).
- **engine.py** — event loop and accounting. Signals at bar *k* fill at bar *k+1* open — no look-ahead by construction.
- **gates.py** — promotion gates from Bailey & López de Prado: Deflated Sharpe Ratio, Probability of Backtest Overfitting (CSCV), and an append-only trial ledger so every backtest ever run counts toward the multiple-testing correction.
- **improve.py** — parameter sweeps through the gates plus perturbation stability checks. A change only "promotes" if DSR > 0.95, PBO < 0.15 and the return is positive — research proposes, the gates dispose.

## Deribit specifics handled

- Inverse (coin-margined) perp PnL: `PnL_BTC = contracts × $10 × (1/entry − 1/exit)`.
- Funding every 8h as a separate ledger event: longs pay shorts when the rate is positive.
- 365-day annualisation (crypto trades 24/7); fees and spread are config, not hard-coded truth.
- Paper mode runs on live public data (real books, simulated fills). Testnet mode is for API/lifecycle validation only — its books are too thin for PnL to mean anything.

## First real-data run (180 days hourly, Dec 2026)

- Trend/vol-target: −0.8% with 3,851 fills — churn eats the edge at taker fees. Exactly the failure mode the gates exist to catch.
- Funding carry: +0.11% with 4 fills, max drawdown 0.04% — small, boring, positive.

Neither passes the promotion gates yet. That is the point: the framework's job is to say no until a strategy earns yes.

## Run

```bash
pip install -r requirements.txt
python -m pytest -q
```

```python
from btc_live_trading.feed import load_replay
from btc_live_trading.improve import run_backtest
from btc_live_trading.strategy import FundingCarry

result = run_backtest(FundingCarry, lambda: load_replay(resolution=60, days=180))
print(result)
```

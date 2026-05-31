# Dhan Option-Chain Premium Engine

Generate clean, **tradable** option-premium data for Nifty 50 and other Indian
indices (Bank Nifty, Fin Nifty, Midcap, Sensex, Bankex, ...) from the
[DhanHQ v2 API](https://dhanhq.co/docs/v2/option-chain/).

It fetches the live option chain, enriches every strike with trade-relevant
fields, scores each contract for tradability, computes chain-level analytics,
and can persist time-stamped snapshots for backtesting. A built-in synthetic
generator lets you run the whole thing **without any credentials**.

---

## What it produces

For each underlying + expiry you get a tidy table (one row per strike per side):

| Group | Fields |
|-------|--------|
| Context | `underlying, segment, expiry, snapshot_ts, spot` |
| Contract | `strike, option_type, moneyness, is_atm, dist_from_spot, dist_pct` |
| Price | `last_price, average_price, prev_close, bid, ask, mid, spread, spread_pct` |
| Value | `intrinsic, time_value, premium_per_lot, lot_size` |
| Greeks/IV | `iv, delta, gamma, theta, vega` |
| Flow | `oi, prev_oi, oi_change, oi_change_pct, volume` |
| Tradability | `quality_score (0-100), liquidity_tier (A-D), tradable (bool)` |

Plus a chain-level analytics object: ATM strike, ATM straddle & implied
**expected move**, PCR (OI & volume), **max pain**, support/resistance
(max-OI strikes), ATM IV, IV skew, and a synthetic forward (put-call parity).

---

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Run without credentials (mock mode)

```bash
python examples/run_demo.py
# or via the CLI
PYTHONPATH=src python -m dhan_optionchain NIFTY --mock --top 8
```

## Run against the live Dhan API

1. Copy `.env.example` to `.env` and fill in your credentials:

   ```
   DHAN_CLIENT_ID=1000000001
   DHAN_ACCESS_TOKEN=<your JWT access token>
   ```

   Generate the access token from the Dhan web app → Profile → DhanHQ APIs.

2. Run:

   ```bash
   # nearest active expiry, only liquid strikes within 5% of spot
   PYTHONPATH=src python -m dhan_optionchain NIFTY \
       --min-oi 100000 --min-volume 50000 --max-spread-pct 2 --max-dist-pct 5 \
       --out-dir data --fmt parquet

   # list active expiries
   PYTHONPATH=src python -m dhan_optionchain NIFTY --list-expiries

   # a specific expiry, full chain
   PYTHONPATH=src python -m dhan_optionchain BANKNIFTY --expiry 2025-06-26 --full
   ```

### Python API

```python
from dhan_optionchain import generate_option_premium
from dhan_optionchain.tradability import TradabilityConfig

res = generate_option_premium(
    "NIFTY",
    mock=False,                       # uses DHAN_* env vars
    tradability=TradabilityConfig(min_oi=100_000, max_spread_pct=2.0, max_dist_pct=5.0),
    out_dir="data",
)
print(res.summary)
res.tradable.head()          # DataFrame of tradable strikes
res.analytics                # dict of chain metrics
```

---

## How "tradable" is decided

A contract is flagged `tradable` only if it clears hard gates (two-sided quote,
min OI, min volume, spread under `max_spread_pct`, within `max_dist_pct` of
spot). It also gets a 0-100 `quality_score` blending log-scaled OI & volume,
spread tightness, and proximity to the money, bucketed into liquidity tiers
A/B/C/D. Tune all thresholds via `TradabilityConfig` or CLI flags.

## Notes & limits

- **Rate limit:** the client enforces the API's 1-request-per-3-seconds rule
  automatically (configurable via `DHAN_MIN_REQUEST_INTERVAL`).
- **Lot sizes / security IDs:** `config.INDEX_REGISTRY` ships sensible defaults;
  `instruments.py` can resolve them dynamically from Dhan's scrip master so the
  system stays correct when the exchange revises lot sizes.
- Snapshots are written under `data/<UNDERLYING>/<EXPIRY>/` and appended to a
  rolling `<UNDERLYING>_timeseries.csv` for building a history.

## Tests

```bash
pytest -q
```


---

# SMC / ICT Scalping Engine

A Smart-Money-Concepts / ICT decision engine (`dhan_optionchain.smc`) that reads
**price action on the underlying index** to find high reward:risk scalps and maps
them to liquid option strikes.

## Honest expectations (read this first)

- **No indicator can guarantee a 70% win rate.** High RR and high win rate pull
  in opposite directions. This engine is built to maximise *expectancy*
  (RR x win rate) and lets you trade off win rate vs RR explicitly.
- The way it reaches a **70%+ green rate** is a **scale-out exit**: take a partial
  at a near target (high hit-rate), move the stop to **breakeven**, and let a
  runner go to the full structural target for the big RR.
- The backtest numbers below come from a **synthetic generator** that deliberately
  contains SMC patterns, so they are optimistic. **You must validate on real Dhan
  intraday history and forward-test before risking capital.** This is software and
  analytics, not trading advice.

## The model

```
liquidity sweep  ->  CHoCH / displacement (structure shift)
                 ->  price retraces into the FVG / order block  (PULLBACK ENTRY)
                 ->  in a discount (longs) / premium (shorts) zone
                 ->  during an allowed killzone (NSE/IST sessions)
                 ->  aligned with the higher-timeframe bias
```

Each present element adds to a confluence score (max ~9); only setups above a
score **and** a minimum reward:risk are emitted. Entry is at the **proximal edge
of the FVG/OB** (tight stop just beyond the swept extreme), target is the opposing
resting liquidity. Data comes from Dhan's intraday candles
(`POST /v2/charts/intraday`).

Building blocks (all individually tested):
`structure.py` (swings, BOS, CHoCH) · `concepts.py` (FVG, order blocks,
liquidity pools/sweeps, premium/discount, OTE) · `killzones.py` (IST sessions) ·
`signals.py` (confluence + RR/SL/TP) · `engine.py` (option mapping + live loop) ·
`backtest.py` (win rate / expectancy / profit factor).

## Use it

```bash
# Offline demo (no credentials): sample trade plan + aggregate backtest
python examples/run_smc_demo.py

# Backtest on synthetic sessions and tune the win-rate / RR tradeoff
PYTHONPATH=src python -m dhan_optionchain.smc backtest NIFTY --mock --ignore-killzone \
    --min-rr 2.5 --tp1-r 0.75 --mock-sessions 80
#   tp1-r 0.5  -> ~87% win rate (smaller RR captured early)
#   tp1-r 0.75 -> ~78% win rate   (default)
#   tp1-size 0 -> single full target, ~50% win rate but highest avg RR

# Live: poll real data and stream option trade plans (needs DHAN_* creds)
PYTHONPATH=src python -m dhan_optionchain.smc live NIFTY --interval 1 --htf-interval 15
```

### Live trade plan output (example)

```
[B] CE 25700 2025-06-26  dir=bull  entry~176.4  SL=150.6  TP1(50%)=195.8 ->BE  TP2=253.8  optRR=3.0
    spot=25688.4  idx entry/SL/TP=25666.6/25617.2/25814.7  zone=[25654.2-25666.6]
    riskPremium=14.6%  capRisk=1935.0 x1lot  liq=A(95.92)
    why: CHoCH, FVG[25654.20-25666.60], OB, kz:open_drive
```

### Key knobs

| Flag | Meaning |
|------|---------|
| `--min-rr` | minimum reward:risk to accept a setup |
| `--min-confluence` | minimum confluence score (sweep=2, CHoCH=2, FVG=1, OB=1, zone=1, killzone=1, HTF=1) |
| `--tp1-r` / `--tp1-size` | scale-out target (in R) and fraction taken; drives win rate |
| `--no-breakeven` | keep original stop instead of moving to BE after TP1 |
| `--target-delta` | option strike selection (0.5 ≈ ATM; higher = ITM) |
| `--max-premium-sl-pct` | hard cap on premium risk per trade |
| `--no-htf` / `--ignore-killzone` | relax the bias / session filters |

### Python API

```python
from dhan_optionchain.smc import ScalpEngine, EngineConfig
from dhan_optionchain.smc.signals import SignalConfig

eng = ScalpEngine(EngineConfig(underlying="NIFTY",
                               signal=SignalConfig(min_rr=2.5, min_confluence=5.0)),
                  mock=False)   # uses DHAN_* env vars
plan = eng.decide()             # -> TradePlan or None on the latest candle
if plan:
    print(plan.summary)
```


---

# Validation: Walk-Forward + Paper Trading

Two tools to measure the **real** edge before risking capital, plus a public
data feed so you can do it now without Dhan credentials.

## Real data, no credentials

`datafeed.fetch_yahoo` pulls real index candles from Yahoo Finance
(`^NSEI` etc.) — handy for validation. `datafeed.fetch_intraday_range` pulls real
**Dhan** intraday history, chunked into <=90-day windows (the API's per-request
limit) with on-disk caching. (Yahoo data source: Yahoo Finance chart API.)

```python
from dhan_optionchain.smc.datafeed import fetch_yahoo
nifty = fetch_yahoo("NIFTY", interval="5m", range_="60d")   # real candles
```

## Walk-forward analysis

Optimises parameters on an in-sample window, validates on the *next, unseen*
window, and rolls forward — the aggregated out-of-sample result is a far more
honest estimate than one big backtest.

```bash
PYTHONPATH=src python -m dhan_optionchain.smc walkforward NIFTY \
    --source yahoo --yf-interval 5m --yf-range 60d \
    --train-bars 500 --test-bars 150 --objective expectancy --show-folds
```

## Paper trading (live or replay)

Runs the engine without sending orders. A position state machine mirrors the
backtest exits (TP1 scale-out -> breakeven -> runner) and every event is logged
to JSONL. `replay` is a fast, deterministic dry-run over history; `run_live`
polls real data.

```bash
# dry-run over real NIFTY history
PYTHONPATH=src python -m dhan_optionchain.smc paper NIFTY \
    --source yahoo --yf-interval 5m --yf-range 60d --log-path data/paper/nifty.jsonl

# read accumulated stats back from the log
PYTHONPATH=src python -m dhan_optionchain.smc paper NIFTY --stats --log-path data/paper/nifty.jsonl

# live paper trading (needs DHAN_* creds)
PYTHONPATH=src python -m dhan_optionchain.smc paper NIFTY --interval 5 --poll-seconds 60
```

## Honest findings on real NIFTY (the important part)

Measured on real `^NSEI` candles (Yahoo), default scale-out (TP1 0.75R/50% + BE):

| Data | Sample | Win rate | Expectancy | Profit factor |
|------|--------|----------|------------|---------------|
| Synthetic (mock) | ~90 trades | ~78% | +0.48R | ~3.2 |
| Real NIFTY 5m, single backtest | 5–8 trades | ~60–67% | +0.2R | high (tiny n) |
| **Real NIFTY 5m, walk-forward (OOS)** | **~27 trades** | **~52%** | **+0.16R** | **~1.9** |

Takeaways:

- The **synthetic numbers are optimistic** — the mock generator embeds clean SMC
  patterns. Real markets are messier; the out-of-sample edge is **smaller and
  closer to breakeven**.
- The model is **very selective** on real data (a handful of setups per month on
  5m), so win-rate figures are **not yet statistically significant**.
- **A 70% real win rate is not demonstrated** on real data with current settings.
  Getting there responsibly needs: more history (Dhan's 5-year intraday),
  transaction-cost & slippage modelling, lower-timeframe data, and further
  feature work — all measurable with the walk-forward + paper tools here.

**This is analytics/decision-support software, not trading advice or a profit
guarantee. Validate thoroughly and forward-test before trading real capital.**


---

# Multiple strategies (pluggable) + multi-timeframe workflow

The engine now supports several strategies behind one interface
(`smc/strategies.py`), selectable individually or together. Adding a new model is
a matter of subclassing `Strategy` and registering it.

| Strategy | Idea | Entry |
|----------|------|-------|
| `pullback` | sweep -> CHoCH/displacement -> retrace into FVG/OB | zone edge |
| `turtle_soup` | false breakout of a prior external high/low (PDH/PDL or prior HTF candle), then reversal | reclaim close |
| `crt` | **Candle Range Theory**: prior HTF candle = range; current HTF candle sweeps one side and reclaims, then expands to the opposite side / external liquidity | reclaim close |

An **internal-liquidity sweep** (a minor swing taken just before entry) upgrades
the confluence score and is logged in the trade's reasons.

## The Indian-session workflow (as suggested)

NSE trades ~6 hours, so only ~6 hourly candles form per day. The engine is wired
for: **read the 1H timeframe for HTF bias + the CRT range, then execute on 1m/3m**.

```bash
# 1H bias + 1H CRT range, execute on 3-minute candles, all strategies
PYTHONPATH=src python -m dhan_optionchain.smc decide NIFTY \
    --interval 3 --htf-interval 60 --range-interval 60 --strategy all

# backtest a single strategy on real NIFTY (5m exec, 60m bias/range)
PYTHONPATH=src python -m dhan_optionchain.smc backtest NIFTY --source yahoo \
    --yf-interval 5m --yf-range 60d --yf-htf-interval 60m --range-interval 60 \
    --strategy crt
```

`EngineConfig` knobs: `interval` (exec TF), `htf_interval` (bias), `range_interval`
(CRT range), `strategies` (list or "all"). Defaults now favour the 1H->LTF flow
(`interval="3"`, `htf_interval="60"`).

## Honest findings on real NIFTY (60 days, 5m exec / 60m bias+range)

| Strategy | Trades | Win rate | Expectancy | Profit factor |
|----------|--------|----------|------------|---------------|
| pullback | 6 | ~67% | +0.15R | ~2.5 |
| turtle_soup | 19 | ~42% | -0.20R | ~0.65 |
| crt | 3 | ~33% | -0.12R | ~0.83 |
| all combined | 26 | ~46% | -0.15R | ~0.69 |

Takeaways (unchanged in spirit from before):

- On **synthetic** data all strategies look great (the combined set shows ~74%
  win rate, PF ~3.2) because the generator embeds clean SMC patterns.
- On **real NIFTY**, only `pullback` is positive on a small sample; `turtle_soup`
  and `crt` as implemented are **not yet edges** — they need target/filter
  refinement, transaction-cost modelling, more history, and larger samples
  before any live use.
- The value here is the **pluggable framework + honest measurement harness**, not
  a finished money-maker. Validate and forward-test (paper) before trading.

This remains decision-support software, not trading advice or a profit guarantee.


---

# Transaction costs & slippage (net PnL)

Paper trading and replay can now report **net** PnL after real-world friction,
not just gross R-multiples - the make-or-break factor for any scalping edge.

`smc/costs.py` provides a configurable `CostModel` for the Indian option-buyer:

- **Brokerage** - flat per order (Dhan style: `min(Rs 20, 0.03% of turnover)`)
- **STT** - on the sell side, % of premium turnover
- **Exchange transaction**, **SEBI turnover**, **GST** (on brokerage+exch+SEBI)
- **Stamp duty** - on buy-side turnover
- **Slippage** - configurable in bps of premium and/or fixed ticks, applied so
  buys fill higher and sells fill lower than the modelled premium

> Statutory rates change with budgets/circulars and differ by broker. The
> defaults reflect the post-2024 Indian options regime but are **fully
> configurable** - verify against your own contract notes. This is modelling for
> decision support, not tax/financial advice.

## Use it

```bash
# gross (no costs)
PYTHONPATH=src python -m dhan_optionchain.smc paper NIFTY --source yahoo \
    --yf-interval 5m --yf-range 60d --strategy pullback --costs none

# net after default Indian charges + 5bps slippage
PYTHONPATH=src python -m dhan_optionchain.smc paper NIFTY --source yahoo \
    --yf-interval 5m --yf-range 60d --strategy pullback --costs default

# stress test with conservative slippage (15bps + 1 tick/side)
... --costs conservative          # or: --slippage-bps 20
```

The summary line now shows `gross / costs (chg+slip) / NET`, e.g.:

```
paper: closed=6 win_rate=66.67% ... total=1.49R | gross=5338 costs=264 (chg 191+slip 73) NET=5074
```

### Python

```python
from dhan_optionchain.smc import PaperTrader, CostModel
from dhan_optionchain.smc.engine import ScalpEngine, EngineConfig

eng = ScalpEngine(EngineConfig(strategies=["pullback"]), mock=True)
pt = PaperTrader(eng, costs=CostModel(slippage_bps=8))
stats = pt.replay(candles_df, htf_df=htf_df)
print(stats.summary)            # win rate, gross, charges, slippage, NET
```

## Honest finding

On the small real-NIFTY `pullback` sample (6 trades, ~67% win rate), default
costs trimmed roughly Rs 264 of ~Rs 5,338 gross (~5%), and conservative slippage
~Rs 455 (~9%). Costs scale with **number of trades and how tight the stops are**,
so higher-frequency / smaller-RR variants are hit much harder. Always measure
**net**, on a large out-of-sample set, before trusting any edge. Still
decision-support software - not trading advice or a profit guarantee.

# 04 — Dispersion Strategy (Correlation Risk Premium)

> **Domain:** Equity derivatives · Systematic vol & correlation trading
> **Goal:** Build a **research prototype** of a systematic dispersion /
> correlation-risk-premium strategy, conditioned on a regime filter.

---

## 1. Business context

In equity derivatives, **dispersion trading** exploits the fact that
implied correlation embedded in index option prices tends to overshoot
the correlation actually realised by the underlying basket. Selling
index variance and buying single-name (or sector) variance harvests
this correlation **risk premium**.

Two practical realities make this hard:

1. **Full options data** (SPX + single names) is not freely available.
2. The premium is **regime-dependent** — it compresses or even inverts
   in crises.

This project demonstrates a **research-grade prototype** that addresses
both: it uses **proxies** for implied correlation (VIX & sector-ETF
implied vols) and **conditions** the signal on a regime filter (HMM on
returns / volatility).

> **This is not a production trading system.** P&L is simulated via the
> premium dynamics, not via real option books. The honest scope of the
> prototype is documented inline.

## 2. Objective

Build a defensible, end-to-end, **systematic** dispersion / correlation
risk-premium prototype: signal → regime filter → portfolio → risk
management → backtest → performance report.

## 3. Dataset

| Attribute | Value |
|---|---|
| Source | Yahoo Finance (`yfinance`) |
| Universe | SPX (^GSPC), VIX (^VIX), sector ETFs (XLK / XLF / …), liquid single names |
| Frequency | Daily |
| Backtest span | 2008-09 → 2024-12 (~16.3 years, 4,115 trading days) |

Data is fetched on the fly into `data/cache/`. No file is versioned.

## 4. Methodology

1. **Data loading** — daily prices, VIX, sector ETF vol proxies.
2. **Preprocessing** — returns, realised covariance and correlation.
3. **Features** — implied-correlation proxy (from VIX + sector vols),
   realised correlation forecast (HAR-RV style), premium = implied −
   forecast realised.
4. **Regime model** — Hidden Markov Model on returns / volatility.
5. **Signal** — z-scored premium gated by the regime filter.
6. **Portfolio** — exposure engine with vol-target sizing and
   rebalance rules.
7. **Risk management** — drawdown caps, VIX overrides, regime
   exclusions.
8. **Backtest** — strategy P&L vs. benchmarks, with crisis breakdowns
   and rolling Sharpe.
9. **Reporting** — performance tables, regime tables, plots.

## 5. Notebook structure

Single entry-point: [`notebook.ipynb`](notebook.ipynb).

Reference notebooks under `notebooks/`:

| Notebook | Topic |
|---|---|
| `analysis.ipynb` | Full step-by-step analysis (research version) |
| `executed_analysis.ipynb` | Same notebook with executed outputs |

The core pipeline lives in `main.py` and the module folders
(`features/`, `signals/`, `models/`, `portfolio/`, `risk/`, `backtest/`,
`reports/`).

## 6. Main techniques

- HAR-RV style realised-correlation forecast (realised covariance,
  realised correlation)
- VIX + sector-ETF implied vol proxy for implied correlation
- Hidden Markov Model regime filter (`hmmlearn`)
- z-score signal with regime conditioning
- Vol-target portfolio construction
- Rolling backtest with Sharpe, drawdowns, regime decomposition

## 7. Key outputs

- `reports/main_metrics.csv` — headline backtest metrics
- `reports/strategy_comparison.csv` — strategy vs. benchmark
- `reports/regime_performance.csv` — performance by regime
- `reports/crisis_performance.csv` — performance in crisis episodes
- `reports/trade_report.csv` — trade-level summary
- `reports/figures/` — equity curves, drawdowns, rolling Sharpe,
  implied vs. realized, regime analysis, signal diagnostics,
  exposure diagnostics, trade distribution, stress episodes
- `outputs/` — additional exports

## 8. How to run

See [`instructions.md`](instructions.md). Quick path:

```bash
cd projects/04_dispersion_strategy
python main.py            # produces all artefacts (cache + plots + CSVs)
jupyter lab notebook.ipynb
```

The notebook displays the artefacts produced by `main.py`. To explore
the underlying logic, open `notebooks/analysis.ipynb`.

## 9. Results summary

Backtest 2008-09 to 2024-12 (~16.3 years, simulated P&L on the
premium dynamics — see Limitations).

| Strategy | Ann. return | Ann. vol | Sharpe | Max DD | % time invested |
|---|---:|---:|---:|---:|---:|
| Main (regime-conditional) | 22.4 % | 15.0 % | **1.43** | -12.6 % | 27 % |
| Unconditional (no regime filter) | 26.3 % | 15.6 % | 1.58 | -17.9 % | 30 % |
| Naive baseline (sign of premium) | 38.9 % | 16.3 % | 2.10 | -13.3 % | 85 % |
| Buy & hold long dispersion | -0.9 % | 16.8 % | 0.03 | -27.5 % | 100 % |

**Honest read.** The naive sign-of-premium baseline has the best
Sharpe — the regime filter does **not** improve risk-adjusted
performance vs. an always-on rule. What it buys is a much lower
drawdown (-12.6 % vs -17.9 % unconditional) and ~70 % of the time
flat: the strategy passes through most crises in cash instead of
betting against a regime where the premium has historically inverted.
The high profit factor (124.7) and skew (5.0) on the main strategy
reflect the few large gains in stress regimes; absolute return numbers
should be read with that distribution in mind.

Performance by regime (HMM, 4 states):

| Regime | % time | Ann. return | Sharpe |
|---|---:|---:|---:|
| Elevated | 35 % | 26.5 % | 1.61 |
| Stress | 32 % | 20.4 % | 1.84 |
| Crisis | 10 % | 1.3 % | 1.29 |
| Calm | 23 % | 23.0 % | 1.18 |

Crisis episodes (P&L only on days inside the episode):

| Episode | Days | Total P&L | Max DD |
|---|---:|---:|---:|
| GFC 2008 | 98 | +12.2 % | -1.8 % |
| Euro Crisis 2011 | 26 | 0 % (flat) | 0 % |
| China deval 2015 | 54 | 0 % (flat) | 0 % |
| Volmageddon 2018 | 43 | +5.2 % | -2.7 % |
| COVID 2020 | 52 | +2.1 % | 0 % |
| Rate shock 2022 | 124 | +6.4 % | -3.3 % |

**Methodology caveat (look-ahead).** The HMM regime model is fit on
the full sample, so the regime labels at time *t* are informed by
data after *t*. A walk-forward refit is on the next-steps list; the
unconditional baseline is the honest "no-look-ahead" comparison and
its Sharpe (1.58) is the more conservative number to quote.

## 10. Limitations

- **No real options data.** Implied correlation is approximated via
  VIX + sector-ETF vols.
- **Simulated P&L.** Cash legs (variance swaps / straddles) are not
  implemented; P&L is proxied by premium moves.
- **No real bid-ask, slippage or financing.**
- **Regime model is unsupervised and fit in-sample** — the HMM is
  trained on the full price history, so its regime labels carry
  look-ahead. The unconditional baseline (Sharpe 1.58) is the honest
  reference number; a walk-forward refit is in Next Steps.
- **Single-source data** (Yahoo) is sufficient for research but not
  production-grade.

## 11. Summary

Research prototype of a systematic dispersion / correlation
risk-premium strategy on ~16 years of daily data (2008-09 → 2024-12).
Implied correlation proxied via VIX + sector-ETF vols, realised
forecast via HAR-RV, regime conditioning via a 4-state HMM, sizing by
vol-target. The regime-conditional strategy delivers Sharpe 1.43 with
max drawdown -12.6 % at 27 % time invested, against a naive
sign-of-premium baseline at Sharpe 2.10 / DD -13.3 % — the regime
filter trades Sharpe for a much smaller drawdown and crisis exposure.
HMM is fit in-sample; walk-forward and real options data are the next
honest improvements.

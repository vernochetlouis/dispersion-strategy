# Project 04 — Dispersion Strategy · Run instructions

## 1. Prerequisites

- Python 3.11
- Unified portfolio env `ds_finance_portfolio_env`.
- Internet access (Yahoo Finance via `yfinance`).

## 2. Run the pipeline

```bash
cd projects/04_dispersion_strategy
python main.py
```

`main.py` orchestrates the full pipeline: data loading → preprocessing
→ features → regime model → signal → portfolio → risk management →
backtest → reporting. Artefacts land in `reports/` and `reports/figures/`.

The data cache is written under `data/cache/` and is **not** versioned.

## 3. Open the master notebook

```bash
jupyter lab notebook.ipynb
```

The notebook is the main summary: it loads the artefacts produced by
`main.py` and displays them with commentary.

For the underlying research logic, open `notebooks/analysis.ipynb` or
`notebooks/executed_analysis.ipynb`.

## 4. Folder map

| Path | Content |
|---|---|
| `main.py` | Full pipeline entry-point |
| `config/` | Strategy parameters |
| `preprocessing/` | Returns, realised cov & corr |
| `features/` | Implied / realised correlation features |
| `models/` | Correlation forecast + HMM regime |
| `signals/` | Premium signal + regime conditioning |
| `portfolio/` | Exposure engine, vol target |
| `risk/` | Drawdown caps, VIX overrides |
| `backtest/` | Engine + performance metrics |
| `reports/` | CSVs + `figures/` |
| `data/cache/` | Local price cache (not versioned) |
| `outputs/` | Additional exports (not versioned by default) |
| `notebooks/` | Step-by-step research notebooks |

## 5. Troubleshooting

- **`yfinance` rate-limited / 429** — wait or rerun later; cache will
  be reused.
- **HMM did not converge** — vary the seed / number of states in
  `config/`.
- **No figures produced** — make sure `main.py` ran end-to-end (look
  for the final log line).

## 6. What NOT to do

- Do **not** use `QPE_QC_env`.
- Do **not** treat the simulated P&L as a tradable signal.
- Do **not** commit anything from `data/cache/` or any API key.

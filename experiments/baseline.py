"""Single-source baseline experiments (ski-area center, skier device calls).

  validate   simulator vs exact Erlang C formula (M/M/c special case)
  calibrate  false-call share vs the Kita-Alps record (134 of 919 calls)
  e0         device adoption x dispatchers, no mitigation
"""
import itertools

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.erlang import mean_wait, prob_wait_at_most
from experiments.common import FIGURES, RAW, TABLES, parallel, pct
from sim.baseline import load_params, simulate, summarize, with_overrides


def validate():
    """With machine calls and background work off, the simulator is an M/M/c
    queue and must match Erlang C."""
    rho, seeds = 0.7, 10   # each dispatcher busy 70% of the time
    base = load_params()
    rows = []
    for c in [1, 2, 3]:
        mu = 1 / base["human_calls"]["service_mean_min"]
        lam = rho * c * mu
        p = with_overrides(base, center__dispatchers=c, center__background_load=0.0,
                           devices__adoption=0.0, human_calls__per_day=lam * 1440,
                           human_calls__weekend_multiplier=1.0, human_calls__diurnal=False)
        sims = [simulate(p, s)[0] for s in range(seeds)]
        rows.append({"dispatchers": c,
                     "sim_mean_wait_s": np.mean([d.wait.mean() for d in sims]) * 60,
                     "formula_mean_wait_s": mean_wait(c, lam, mu) * 60,
                     "sim_within_15s": np.mean([(d.wait <= 0.25).mean() for d in sims]),
                     "formula_within_15s": prob_wait_at_most(0.25, c, lam, mu)})
    out = pd.DataFrame(rows)
    out["wait_error_pct"] = 100 * (out.sim_mean_wait_s / out.formula_mean_wait_s - 1)
    out.to_csv(TABLES / "validation_erlang_c.csv", index=False)
    print(out.round(3).to_string(index=False))

    fig, ax = plt.subplots(figsize=(5, 3.5))
    x = np.arange(len(out))
    ax.bar(x - 0.2, out.formula_mean_wait_s, 0.4, label="Erlang C (exact)")
    ax.bar(x + 0.2, out.sim_mean_wait_s, 0.4, label="Simulation")
    ax.set_xticks(x, [f"{c} dispatcher{'s' if c > 1 else ''}" for c in out.dispatchers])
    ax.set_ylabel("Mean wait (seconds)")
    ax.set_title("Simulator vs exact M/M/c result (load 70%)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_validation.png", dpi=200)
    print("\nPASS: error below 5%" if out.wait_error_pct.abs().max() < 5 else "\nFAIL: error above 5%")


def calibrate():
    """Default inputs should reproduce the Kita-Alps record: ~24 calls/day,
    ~3.4 false device calls/day, false share 134/919 = 14.6%."""
    p = load_params()
    runs = pd.DataFrame([summarize(*simulate(p, s), p) for s in range(p["sim"]["seeds"])])
    out = pd.DataFrame({
        "metric": ["calls_per_day", "false_per_day", "false_share"],
        "simulated": [runs.calls_per_day.mean(), runs.false_per_day.mean(), runs.false_share.mean()],
        "observed_kita_alps": [919 / 39, 134 / 39, 134 / 919],
    })
    out.to_csv(TABLES / "calibration.csv", index=False)
    print(out.round(3).to_string(index=False))
    share = runs.false_share.mean()
    print("\nPASS: false share within 10-20%" if 0.10 <= share <= 0.20 else "\nFAIL: recheck config")


def _e0_run(args):
    adoption, c, seed = args
    p = with_overrides(load_params(), devices__adoption=adoption, center__dispatchers=c)
    return {"adoption": adoption, "dispatchers": c, "seed": seed, **summarize(*simulate(p, seed), p)}


def e0():
    adoption, dispatchers = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5], [1, 2, 3, 4]
    seeds = range(load_params()["sim"]["seeds"])
    raw = parallel(_e0_run, list(itertools.product(adoption, dispatchers, seeds)), chunksize=4)
    raw.to_csv(RAW / "e0_raw.csv", index=False)
    g = raw.groupby(["adoption", "dispatchers"])
    summary = g.mean(numeric_only=True).drop(columns="seed")
    summary["peak15_ci95"] = 1.96 * g.human_within_15s_peak.std() / np.sqrt(g.size())
    summary.round(4).to_csv(TABLES / "e0_baseline.csv")
    print(summary[["human_within_15s_peak", "peak15_ci95", "false_per_day", "utilization"]].round(3))

    grid = summary["human_within_15s_peak"].unstack("adoption")
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    im = ax.imshow(grid.values, cmap="RdYlGn", vmin=0.5, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(adoption)), [f"{a:.0%}" for a in adoption])
    ax.set_yticks(range(len(dispatchers)), dispatchers)
    ax.set_xlabel("Device adoption")
    ax.set_ylabel("Dispatchers on duty")
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            v = grid.values[i, j]
            ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=9,
                    fontweight="bold" if v < 0.9 else "normal")
    ax.set_title("Human calls answered within 15 s, weekend ski hours\n(bold = below the 90% standard)")
    fig.colorbar(im, ax=ax, format=pct)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_e0_baseline.png", dpi=200)

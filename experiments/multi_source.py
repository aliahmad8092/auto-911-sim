"""Multi-source experiments (machine-initiated calls from several sources).

  e1  breaking points in two town types (adoption x dispatchers)
  e2  burst structure: same number of false calls, increasingly clustered
  e3  mitigations F1-F10 and bundles, 2 dispatchers, adoption 10/30/50%
  e4  closed-form formula vs simulation (needs e1, e2; uses e3, e7 if present)
  e5  false cardiac alerts and cardiac priority
  e6  sensitivity of the mitigation ranking to background workload
  e7  robustness of the mitigation ranking to staffing (1 and 3 dispatchers)
  e8  sensitivity of the capacity mitigations (F7, F8, F10) to their assumptions
"""
import itertools

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.burst_formula import predict_within
from experiments.common import FIGURES, RAW, TABLES, parallel, pct
from sim.multi_source import load_params, setting, simulate, summarize

TOWNS = ["ski_town", "park_town"]

SMART_A = {"fixes__auto_verify": True, "fixes__verify_skip_critical": True,
           "fixes__robot_callback": True, "fixes__context_mode": True,
           "fixes__separate_line": True, "fixes__heart_first": True}
CAPACITY = {"fixes__preempt_background": True, "fixes__overflow": True,
            "fixes__merge_bursts": True, "fixes__automate_background": True}
POLICIES = {
    "No mitigation": {},
    "F1 Auto-verification": {"fixes__auto_verify": True},
    "F2 Automated callback": {"fixes__robot_callback": True},
    "F3 Context suppression": {"fixes__context_mode": True},
    "F4 Separate machine queue": {"fixes__separate_line": True},
    "F5 Cardiac priority": {"fixes__heart_first": True},
    "F6 Additional dispatcher": {"fixes__extra_dispatchers": 1},
    "F7 Pausable background work": {"fixes__preempt_background": True},
    "F8 Overflow to neighbor": {"fixes__overflow": True},
    "F9 Burst merging": {"fixes__merge_bursts": True},
    "F10 Background automation": {"fixes__automate_background": True},
    "Bundle A (F1-F5)": {**SMART_A, "fixes__verify_skip_critical": False},
    "Bundle A, smart verification": SMART_A,
    "Bundle B (all software)": {**SMART_A, **CAPACITY},
    "Bundle B without overflow": {**SMART_A, **CAPACITY, "fixes__overflow": False},
}
GROUP_COLOR = {"No": "#7f7f7f", "F1": "#4C72B0", "F2": "#4C72B0", "F3": "#4C72B0", "F4": "#4C72B0",
               "F5": "#4C72B0", "F6": "#8172B2", "F7": "#55A868", "F8": "#55A868", "F9": "#55A868",
               "F10": "#55A868", "Bundle": "#C44E52"}


def color(policy):
    return GROUP_COLOR[policy.split()[0]]


def title(town):
    return town.replace("_", " ").title()


def _run(job):
    scenario, adoption, changes, seed, tags = job
    p = setting(load_params(), scenario, adoption, **changes)
    return {**tags, "scenario": scenario, "adoption": adoption, "seed": seed,
            **summarize(*simulate(p, seed), p)}


def run(jobs, name):
    raw = parallel(_run, jobs)
    raw.to_csv(RAW / f"{name}_raw.csv", index=False)
    return raw


# ---------------------------------------------------------------- E1
def e1():
    jobs = [(town, a, {"center__dispatchers": c}, s, {"dispatchers": c})
            for town, a, c, s in itertools.product(TOWNS, [0, .1, .2, .3, .4, .5], [1, 2, 3], range(30))]
    raw = run(jobs, "e1")
    summ = raw.groupby(["scenario", "dispatchers", "adoption"]).mean(numeric_only=True).reset_index()
    summ["within_15s_peak_ci95"] = raw.groupby(["scenario", "dispatchers", "adoption"]) \
        .human_within_15s_peak.std().values * 1.96 / np.sqrt(30)
    summ.drop(columns="seed").to_csv(TABLES / "e1_breaking_points.csv", index=False)
    print(summ.pivot_table(index=["scenario", "dispatchers"], columns="adoption",
                           values="human_within_15s_peak").round(3))

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, town in zip(axes, TOWNS):
        grid = summ[summ.scenario == town].pivot(index="dispatchers", columns="adoption",
                                                 values="human_within_15s_peak")
        im = ax.imshow(grid.values, cmap="RdYlGn", vmin=0.5, vmax=1, aspect="auto")
        ax.set_xticks(range(grid.shape[1]), [f"{a:.0%}" for a in grid.columns])
        ax.set_yticks(range(grid.shape[0]), grid.index)
        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                v = grid.values[i, j]
                ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=9,
                        fontweight="bold" if v < 0.9 else "normal")
        ax.set_title(title(town))
        ax.set_xlabel("Device adoption")
    axes[0].set_ylabel("Dispatchers on duty")
    fig.colorbar(im, ax=axes, format=pct, shrink=0.9)
    fig.suptitle("Human calls answered within 15 s, weekend daytime (bold = below the 90% standard)", y=1.03)
    fig.savefig(FIGURES / "fig_e1_breaking_points.png", dpi=200, bbox_inches="tight")


# ---------------------------------------------------------------- E2
E2_CONFIGS = {
    "2 dispatchers": {"center__dispatchers": 2},
    "3 dispatchers": {"center__dispatchers": 3},
    "2 dispatchers + F9 burst merging": {"center__dispatchers": 2, "fixes__merge_bursts": True},
    "2 dispatchers + Bundle B": {"center__dispatchers": 2, **POLICIES["Bundle B (all software)"]},
}
E2_FORMULA = ["2 dispatchers", "3 dispatchers"]


def e2():
    bursts = [1, 2, 4, 8, 16]
    jobs = [("ski_town", 0.3, {**ch, "sources__ski__burst_mean": b}, s, {"config": name, "burst_mean": b})
            for (name, ch), b, s in itertools.product(E2_CONFIGS.items(), bursts, range(30))]
    raw = run(jobs, "e2")
    cols = ["human_within_15s_peak", "human_over_2min_peak", "human_wait_max_s",
            "critical_wait_max_s", "machine_false_per_day"]
    g = raw.groupby(["config", "burst_mean"])[cols]
    summ = g.mean().reset_index()
    sd = g.std().reset_index()
    for col in cols[:3]:
        summ[col + "_ci95"] = 1.96 * sd[col] / np.sqrt(30)
    summ["formula_15s"] = [
        predict_within(setting(load_params(), "ski_town", 0.3, **E2_CONFIGS[r.config],
                               sources__ski__burst_mean=int(r.burst_mean)))
        if r.config in E2_FORMULA else np.nan for r in summ.itertuples()]
    summ.to_csv(TABLES / "e2_bursts.csv", index=False)
    print("False machine calls per day (before merging) stay about the same:",
          summ.groupby("burst_mean").machine_false_per_day.mean().round(2).to_dict())
    plot_e2(summ)
    print(summ[["config", "burst_mean", "human_within_15s_peak", "formula_15s",
                "human_over_2min_peak", "human_wait_max_s"]].round(3).to_string(index=False))


def plot_e2(summ):
    bursts = sorted(summ.burst_mean.unique())
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    panels = [("human_within_15s_peak", "Answered within 15 s (the standard)"),
              ("human_over_2min_peak", "Share waiting over 2 minutes"),
              ("human_wait_max_s", "Longest wait in the season (minutes)")]
    for ax, (col, name) in zip(axes, panels):
        for cfg in E2_CONFIGS:
            d = summ[summ.config == cfg]
            y, e = d[col], d[col + "_ci95"]
            if col == "human_wait_max_s":
                y, e = y / 60, e / 60
            ax.errorbar(d.burst_mean, y, yerr=e, marker="o", capsize=3, label=cfg)
            if col == "human_within_15s_peak" and cfg in E2_FORMULA:
                ax.plot(d.burst_mean, d.formula_15s, "k--", lw=1)
        ax.set_xscale("log", base=2)
        ax.set_xticks(bursts, bursts)
        ax.set_xlabel("Calls set off by one event (burst size)")
        ax.set_title(name, fontsize=10)
        if col == "human_over_2min_peak":
            ax.yaxis.set_major_formatter(lambda x, _: f"{x:.1%}")
        elif col == "human_within_15s_peak":
            ax.yaxis.set_major_formatter(pct)
    axes[2].plot([], [], "k--", lw=1, label="formula (left panel)")
    axes[2].legend(frameon=False, fontsize=7.5, loc="upper left")
    fig.suptitle("Same number of false calls, increasingly clustered (ski town, 30% adoption)", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_e2_bursts.png", dpi=200)


# ---------------------------------------------------------------- E3
E3_COLS = ["human_within_15s_peak", "human_over_2min_peak", "human_wait_max_s", "critical_wait_mean_s",
           "false_reaching_desk_per_day", "dispatcher_min_on_false_per_day", "rerouted_per_day",
           "utilization"]


def e3():
    jobs = [(town, a, ch, s, {"policy": name, "dispatchers": 2})
            for town, (name, ch), a, s in itertools.product(TOWNS, POLICIES.items(), [.1, .3, .5], range(15))]
    raw = run(jobs, "e3")
    g = raw.groupby(["scenario", "dispatchers", "adoption", "policy"], sort=False)
    summ = g[E3_COLS].mean().reset_index()
    summ["within_15s_peak_ci95"] = (1.96 * g.human_within_15s_peak.std() / np.sqrt(g.size())).values
    summ.to_csv(TABLES / "e3_mitigations.csv", index=False)
    pd.set_option("display.width", 220)
    print(summ[summ.adoption == 0.3].drop(columns=["dispatchers", "adoption"]).round(3).to_string(index=False))
    plot_e3(summ)


def plot_e3(summ):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), sharey=True)
    order = list(POLICIES)
    for ax, town in zip(axes, TOWNS):
        d = summ[(summ.scenario == town) & (summ.adoption == 0.3)].set_index("policy").loc[order]
        y = np.arange(len(order))[::-1]
        ax.barh(y, d.human_within_15s_peak, xerr=d.within_15s_peak_ci95,
                color=[color(p) for p in order], error_kw={"lw": 0.8, "capsize": 2})
        ax.axvline(0.9, color="grey", ls=":", lw=1)
        for yy, v, e in zip(y, d.human_within_15s_peak, d.within_15s_peak_ci95):
            ax.text(v + e + 0.003, yy, f"{v:.1%}", va="center", fontsize=8)
        ax.set_yticks(y, order)
        ax.set_xlim(0.8, 1.03)
        ax.set_xticks(np.arange(0.8, 1.001, 0.04))
        ax.xaxis.set_major_formatter(pct)
        ax.set_title(f"{title(town)}, 2 dispatchers, 30% adoption")
        ax.set_xlabel("Human calls answered within 15 s (weekend daytime)")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_e3_mitigations.png", dpi=200)


# ---------------------------------------------------------------- E4
def e4():
    rows = []
    for r in pd.read_csv(TABLES / "e1_breaking_points.csv").itertuples():
        p = setting(load_params(), r.scenario, r.adoption, center__dispatchers=int(r.dispatchers))
        rows.append({"experiment": "E1 town types", "simulation": r.human_within_15s_peak,
                     "formula": predict_within(p)})
    for r in pd.read_csv(TABLES / "e2_bursts.csv").dropna(subset=["formula_15s"]).itertuples():
        rows.append({"experiment": "E2 bursts", "simulation": r.human_within_15s_peak,
                     "formula": r.formula_15s})
    for fn, name in [("e3_mitigations.csv", "E3/E7 mitigations"), ("e7_staffing_robustness.csv", "E3/E7 mitigations")]:
        path = TABLES / fn
        if not path.exists():
            continue
        for r in pd.read_csv(path).itertuples():
            p = setting(load_params(), r.scenario, r.adoption,
                        **{**POLICIES[r.policy], "center__dispatchers": int(r.dispatchers)})
            rows.append({"experiment": name, "simulation": r.human_within_15s_peak,
                         "formula": predict_within(p)})
    df = pd.DataFrame(rows)
    df["error_points"] = 100 * (df.formula - df.simulation)
    df.to_csv(TABLES / "e4_formula_accuracy.csv", index=False)
    print(df.groupby("experiment").error_points.agg(
        mean="mean", mean_abs=lambda x: x.abs().mean(), max_abs=lambda x: x.abs().max()).round(2))
    print(f"Mean absolute error: {df.error_points.abs().mean():.2f} points over {len(df)} settings")

    fig, ax = plt.subplots(figsize=(4.6, 4.3))
    for name, g in df.groupby("experiment"):
        ax.scatter(g.simulation, g.formula, s=22, label=name)
    lim = [df[["simulation", "formula"]].min().min() - 0.02, 1]
    ax.plot(lim, lim, "k--", lw=1, label="perfect agreement")
    ax.set_xlabel("Simulation")
    ax.set_ylabel("Formula")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(pct)
    ax.set_title("Answered within 15 s: formula vs simulation", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_e4_formula.png", dpi=200)


# ---------------------------------------------------------------- E5
def e5():
    rates = [0.3, 1, 3, 10, 30]
    jobs = [("ski_town", 0.3, {"sources__cardiac__false_per_day_full": r, "fixes__heart_first": hf}, s,
             {"cardiac_false_full": r, "cardiac_priority": hf})
            for r, hf, s in itertools.product(rates, [False, True], range(20))]
    raw = run(jobs, "e5")
    summ = raw.groupby(["cardiac_false_full", "cardiac_priority"])[
        ["human_within_15s_peak", "critical_wait_mean_s"]].mean().reset_index()
    summ["false_cardiac_per_day"] = summ.cardiac_false_full * 0.3
    # survival after cardiac arrest falls about 10% per minute without help
    summ["survival_loss_pct_from_wait"] = summ.critical_wait_mean_s / 60 * 10
    summ.to_csv(TABLES / "e5_cardiac.csv", index=False)
    print(summ.round(3).to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for hf, g in summ.groupby("cardiac_priority"):
        lab = "F5 cardiac priority on" if hf else "F5 off"
        axes[0].plot(g.false_cardiac_per_day, g.human_within_15s_peak, marker="o", label=lab)
        axes[1].plot(g.false_cardiac_per_day, g.critical_wait_mean_s, marker="o", label=lab)
    ticks = sorted(summ.false_cardiac_per_day.unique())
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
        ax.minorticks_off()
        ax.set_xlabel("False cardiac alerts per day (30% adoption)")
        ax.legend(frameon=False)
    axes[0].axhline(0.9, color="grey", ls=":", lw=1)
    axes[0].set_ylim(0.8, 0.95)
    axes[0].set_ylabel("Human calls answered within 15 s")
    axes[0].yaxis.set_major_formatter(pct)
    axes[1].set_ylim(0, 10)
    axes[1].set_ylabel("Wait of a real cardiac alert (s)")
    fig.suptitle("Effect of false cardiac alerts on a two-dispatcher center")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_e5_cardiac.png", dpi=200)


# ---------------------------------------------------------------- E6
E6_POLICIES = ["No mitigation", "F1 Auto-verification", "F4 Separate machine queue",
               "Bundle A, smart verification", "Bundle B (all software)", "F6 Additional dispatcher"]


def e6():
    jobs = [("ski_town", 0.3, {**POLICIES[n], "center__background_load": bg}, s,
             {"policy": n, "background_load": bg})
            for n, bg, s in itertools.product(E6_POLICIES, [0.2, 0.3, 0.4, 0.5], range(20))]
    raw = run(jobs, "e6")
    summ = raw.groupby(["background_load", "policy"]).human_within_15s_peak.mean().unstack()[E6_POLICIES]
    summ.to_csv(TABLES / "e6_background_sensitivity.csv")
    print((summ * 100).round(1).to_string())
    print("\nRank at each background level (1 = best):")
    print(summ.rank(axis=1, ascending=False).astype(int).to_string())

    fig, ax = plt.subplots(figsize=(6.4, 4))
    for n in E6_POLICIES:
        ax.plot(summ.index, summ[n], marker="o", label=n)
    ax.axhline(0.9, color="grey", ls=":", lw=1)
    ax.set_xlabel("Background workload (share of dispatcher time)")
    ax.xaxis.set_major_formatter(pct)
    ax.set_ylabel("Human calls answered within 15 s")
    ax.yaxis.set_major_formatter(pct)
    ax.set_title("Sensitivity to background workload (ski town, 30% adoption)", fontsize=10)
    ax.legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_e6_background_sensitivity.png", dpi=200)


# ---------------------------------------------------------------- E7
def e7():
    jobs = [(town, 0.3, {**ch, "center__dispatchers": c}, s, {"policy": name, "dispatchers": c})
            for town, (name, ch), c, s in itertools.product(TOWNS, POLICIES.items(), [1, 3], range(15))]
    raw = run(jobs, "e7")
    g = raw.groupby(["scenario", "dispatchers", "adoption", "policy"], sort=False)
    summ = g[E3_COLS].mean().reset_index()
    summ.to_csv(TABLES / "e7_staffing_robustness.csv", index=False)
    e3 = pd.read_csv(TABLES / "e3_mitigations.csv")
    both = pd.concat([summ, e3[e3.adoption == 0.3][summ.columns]])
    grid = both.pivot_table(index="policy", columns=["scenario", "dispatchers"],
                            values="human_within_15s_peak").loc[list(POLICIES), TOWNS]
    print((grid * 100).round(1).to_string())

    fig, ax = plt.subplots(figsize=(8, 6.2))
    im = ax.imshow(grid.values, cmap="RdYlGn", vmin=0.6, vmax=1, aspect="auto")
    ax.set_yticks(range(len(grid)), grid.index)
    ax.set_xticks(range(grid.shape[1]), [f"{title(t)}\n{c} disp." for t, c in grid.columns])
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            v = grid.values[i, j]
            ax.text(j, i, f"{v:.1%}", ha="center", va="center", fontsize=8,
                    fontweight="bold" if v < 0.9 else "normal")
    ax.axvline(2.5, color="white", lw=3)
    fig.colorbar(im, ax=ax, format=pct, shrink=0.8)
    ax.set_title("Answered within 15 s by staffing level, 30% adoption (bold = below 90%)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_e7_staffing.png", dpi=200)


# ---------------------------------------------------------------- E8
E8_SWEEPS = {
    "F7 Pausable background work": ("fixes__pausable_share", [0.25, 0.5, 0.75],
                                    "share of background tasks that can be paused"),
    "F8 Overflow to neighbor": ("fixes__overflow_available", [0.3, 0.5, 0.7, 0.9],
                                "chance the neighbor center has a free seat"),
    "F10 Background automation": ("fixes__automation_reduction", [0.15, 0.33, 0.5],
                                  "share of background workload automated"),
}
E8_LEVELS = {  # all three assumptions at once
    "pessimistic": {"fixes__pausable_share": 0.25, "fixes__overflow_available": 0.3,
                    "fixes__automation_reduction": 0.15},
    "default": {},
    "optimistic": {"fixes__pausable_share": 0.75, "fixes__overflow_available": 0.9,
                   "fixes__automation_reduction": 0.5},
}


def e8():
    """Sensitivity of the capacity mitigations (F7, F8, F10) and of Bundle B to
    their own uncertain parameters (ski town, 2 dispatchers, 30% adoption)."""
    jobs = []
    for name, (key, values, _) in E8_SWEEPS.items():
        jobs += [("ski_town", 0.3, {**POLICIES[name], key: v}, s, {"policy": name, "value": v})
                 for v, s in itertools.product(values, range(15))]
    for name in ["Bundle B (all software)", "Bundle B without overflow"]:
        jobs += [("ski_town", 0.3, {**POLICIES[name], **ch}, s, {"policy": name, "level": lvl})
                 for (lvl, ch), s in itertools.product(E8_LEVELS.items(), range(15))]
    jobs += [("ski_town", 0.3, POLICIES[n], s, {"policy": n})
             for n, s in itertools.product(["No mitigation", "F6 Additional dispatcher"], range(15))]
    raw = run(jobs, "e8")
    cols = ["human_within_15s_peak", "critical_wait_mean_s", "rerouted_per_day"]
    summ = raw.groupby(["policy", "value", "level"], dropna=False, sort=False)[cols].mean().reset_index()
    summ.to_csv(TABLES / "e8_capacity_assumptions.csv", index=False)
    print(summ.round(3).to_string(index=False))

    ref = {n: summ[summ.policy == n].human_within_15s_peak.iloc[0]
           for n in ["No mitigation", "F6 Additional dispatcher"]}
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8), sharey=True)
    for ax, (name, (_, values, label)) in zip(axes, E8_SWEEPS.items()):
        d = summ[summ.policy == name]
        ax.plot(d.value, d.human_within_15s_peak, marker="o", color="#55A868")
        ax.set_xticks(values, [f"{v:.0%}" for v in values])
        ax.set_xlabel(label, fontsize=8.5)
        ax.set_title(name, fontsize=10)
    d = summ[summ.level.notna()]
    for name, g in d.groupby("policy", sort=False):
        axes[3].plot(g.level, g.human_within_15s_peak, marker="o", color="#C44E52",
                     ls="-" if "without" not in name else "--", label=name)
    axes[3].set_title("Bundles, all three assumptions together", fontsize=10)
    axes[3].set_xlabel("assumption level", fontsize=8.5)
    axes[3].legend(frameon=False, fontsize=7.5)
    for ax in axes:
        ax.axhline(ref["F6 Additional dispatcher"], color="#8172B2", ls=":", lw=1.2)
        ax.axhline(ref["No mitigation"], color="#7f7f7f", ls=":", lw=1.2)
        ax.axhline(0.9, color="black", ls=":", lw=0.6)
    axes[0].yaxis.set_major_formatter(pct)
    axes[0].set_ylabel("Answered within 15 s")
    axes[0].text(0.02, ref["F6 Additional dispatcher"] + 0.003, "F6 additional dispatcher",
                 transform=axes[0].get_yaxis_transform(), fontsize=7.5, color="#8172B2")
    axes[0].text(0.02, ref["No mitigation"] + 0.003, "no mitigation",
                 transform=axes[0].get_yaxis_transform(), fontsize=7.5, color="#7f7f7f")
    fig.suptitle("Sensitivity of capacity mitigations to their own assumptions "
                 "(ski town, 2 dispatchers, 30% adoption)", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_e8_capacity_assumptions.png", dpi=200)

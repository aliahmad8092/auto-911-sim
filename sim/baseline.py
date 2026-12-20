"""Single-source baseline: one small ski-area 911 center receiving human
calls and automatic crash/fall-detection calls from skiers' devices.
Used for validation against Erlang C, calibration, and experiment E0.

Run one season:  python -m sim.baseline
"""
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import simpy
import yaml

DAY_MIN = 1440
CONFIG = Path(__file__).resolve().parents[1] / "config" / "baseline.yaml"


def load_params(path=CONFIG):
    with open(path) as f:
        return yaml.safe_load(f)


def with_overrides(p, **kw):
    """Copy params and override nested keys, e.g. center__dispatchers=3."""
    q = copy.deepcopy(p)
    for key, value in kw.items():
        section, name = key.split("__")
        q[section][name] = value
    return q


def is_weekend(day):
    return day % 7 in (5, 6)


def hour_weights(diurnal):
    """Relative human call rate per hour of day (mean = 1)."""
    if not diurnal:
        return np.ones(24)
    w = np.array([0.5] * 7 + [1.3] * 13 + [0.8] * 4)
    return w / w.mean()


def generate_arrivals(p, rng):
    """Piecewise-constant (hourly) Poisson arrivals. Returns sorted list of (time, kind)."""
    hc, dv = p["human_calls"], p["devices"]
    w = hour_weights(hc["diurnal"])
    a0, a1 = dv["active_hours"]
    # total device calls per weekday (false + real)
    dev_weekday = dv["false_calls_per_day_full_adoption"] * dv["adoption"] / (1 - dv["real_emergency_share"])
    calls = []
    for day in range(p["sim"]["days"]):
        wk = is_weekend(day)
        human_day = hc["per_day"] * (hc["weekend_multiplier"] if wk else 1.0)
        device_day = dev_weekday * (dv["weekend_multiplier"] if wk else 1.0)
        for h in range(24):
            start = day * DAY_MIN + h * 60
            n = rng.poisson(human_day / 24 * w[h])
            calls += [(t, "human") for t in start + rng.uniform(0, 60, n)]
            if a0 <= h < a1 and device_day > 0:
                n = rng.poisson(device_day / (a1 - a0))
                for t in start + rng.uniform(0, 60, n):
                    real = rng.random() < dv["real_emergency_share"]
                    calls.append((t, "device_real" if real else "device_false"))
    calls.sort()
    return calls


def simulate(p, seed):
    """Run one season. Returns (call log DataFrame, stats dict)."""
    rng = np.random.default_rng(seed)
    env = simpy.Environment()
    c = p["center"]["dispatchers"]
    dispatchers = simpy.PriorityResource(env, capacity=c)
    URGENT, ROUTINE = 0, 1  # 911 calls before background work and callbacks
    hc, dv = p["human_calls"], p["devices"]
    log = []
    stats = {"busy_min": 0.0, "patrol_searches": 0, "callbacks": 0}

    def work(minutes):
        stats["busy_min"] += minutes
        yield env.timeout(minutes)

    def background(mean_gap):
        """Radio traffic, non-emergency lines, paperwork: keeps dispatchers partly busy."""
        while True:
            yield env.timeout(rng.exponential(mean_gap))
            env.process(background_task())

    def background_task():
        with dispatchers.request(priority=ROUTINE) as req:
            yield req
            yield from work(rng.exponential(p["center"]["background_task_mean_min"]))

    def second_callback():
        yield env.timeout(dv["retry_delay_min"])
        with dispatchers.request(priority=ROUTINE) as req:
            yield req
            stats["callbacks"] += 1
            yield from work(dv["callback_min"])
        if rng.random() < dv["second_callback_reach_prob"]:
            return
        with dispatchers.request(priority=ROUTINE) as req:  # never reached -> brief ski patrol
            yield req
            yield from work(dv["patrol_radio_min"])
        stats["patrol_searches"] += 1

    def handle(kind):
        arrive = env.now
        reached = True
        with dispatchers.request(priority=URGENT) as req:
            yield req
            wait = env.now - arrive
            if kind == "human":
                yield from work(rng.exponential(hc["service_mean_min"]))
            elif kind == "device_real":
                yield from work(rng.exponential(dv["real_device_service_min"]))
            else:  # false device call: answer + first callback, back to back
                stats["callbacks"] += 1
                yield from work(dv["first_contact_min"] + dv["callback_min"])
                reached = rng.random() < dv["first_callback_reach_prob"]
        log.append((arrive, kind, wait))
        if not reached:
            env.process(second_callback())

    def source(calls):
        for t, kind in calls:
            yield env.timeout(t - env.now)
            env.process(handle(kind))

    env.process(source(generate_arrivals(p, rng)))
    bg = p["center"]["background_load"]
    if bg > 0:  # task rate so that background alone fills `bg` of every dispatcher's time
        env.process(background(p["center"]["background_task_mean_min"] / (bg * c)))
    env.run(until=p["sim"]["days"] * DAY_MIN + p["sim"]["drain_min"])
    df = pd.DataFrame(log, columns=["t", "kind", "wait"])
    return df, stats


def summarize(df, stats, p):
    """Metrics for one simulated season."""
    days = p["sim"]["days"]
    target = p["center"]["answer_target_min"]
    a0, a1 = p["devices"]["active_hours"]
    day = (df.t // DAY_MIN).astype(int)
    hour = ((df.t % DAY_MIN) // 60).astype(int)
    peak = (day % 7 >= 5) & (hour >= a0) & (hour < a1)  # weekend ski hours
    human = df.kind == "human"
    real = df.kind.isin(["human", "device_real"])
    hp = df[human & peak]
    return {
        "human_within_15s": float((df[human].wait <= target).mean()),
        "human_within_15s_peak": float((hp.wait <= target).mean()) if len(hp) else np.nan,
        "real_wait_mean_s": float(df[real].wait.mean() * 60),
        "real_wait_p95_s": float(df[real].wait.quantile(0.95) * 60),
        "false_share": float((df.kind == "device_false").mean()),
        "false_per_day": float((df.kind == "device_false").sum() / days),
        "calls_per_day": float(len(df) / days),
        "patrol_per_day": stats["patrol_searches"] / days,
        "utilization": stats["busy_min"] / (p["center"]["dispatchers"] * days * DAY_MIN),
    }


if __name__ == "__main__":
    params = load_params()
    df, st = simulate(params, seed=1)
    for k, v in summarize(df, st, params).items():
        print(f"{k:24s} {v:.3f}")

"""Discrete-event model of one local emergency center receiving human calls
and machine-initiated calls from several sources (ski, roller coaster,
elderly falls, vehicles, cardiac alerts), with bursts and ten mitigations.

Quick check:  python -m sim.multi_source
"""
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import simpy
import yaml

DAY_MIN = 1440
CONFIG = Path(__file__).resolve().parents[1] / "config" / "multi_source.yaml"

# Queue priorities (lower is served first)
TOP, NORMAL, MACHINE, ROUTINE, PAUSABLE = 0, 1, 2, 3, 4


def load_params(path=CONFIG):
    with open(path) as f:
        return yaml.safe_load(f)


def setting(p, scenario="ski_town", adoption=0.15, **changes):
    """Copy params for one run. Nested keys use '__', e.g. center__dispatchers=3,
    fixes__auto_verify=True, sources__ski__burst_mean=4."""
    q = copy.deepcopy(p)
    q["scenario"], q["adoption"] = scenario, adoption
    for key, value in changes.items():
        node = q
        *path, last = key.split("__")
        for part in path:
            node = node[part]
        node[last] = value
    return q


def is_weekend(day):
    return day % 7 in (5, 6)


def human_hour_weights(diurnal):
    if not diurnal:
        return np.ones(24)
    w = np.array([0.5] * 7 + [1.3] * 13 + [0.8] * 4)
    return w / w.mean()


def burst_sizes(rng, n_events, mean):
    """Calls per event: 1 if mean == 1, else geometric with that mean (always >= 1)."""
    if mean <= 1:
        return np.ones(n_events, dtype=int)
    return rng.geometric(1 / mean, n_events)


def generate_arrivals(p, rng):
    """All calls of the season as tuples (time, kind, source, real, critical),
    plus the number of burst calls merged into an existing incident (F9)."""
    hc, fx = p["human_calls"], p["fixes"]
    w = human_hour_weights(hc["diurnal"])
    calls, merged = [], 0
    for day in range(p["sim"]["days"]):
        hum = hc["per_day"] * (hc["weekend_multiplier"] if is_weekend(day) else 1.0)
        for h in range(24):
            n = rng.poisson(hum / 24 * w[h])
            calls += [(t, "human", "human", True, False)
                      for t in day * DAY_MIN + h * 60 + rng.uniform(0, 60, n)]

    for name in p["scenarios"][p["scenario"]]:
        s = p["sources"][name]
        a0, a1 = s["hours"]
        false_day = s["false_per_day_full"] * p["adoption"]
        if fx["context_mode"] and s["context"]:
            false_day *= 1 - fx["context_reduction"]
        real_day = s["false_per_day_full"] * p["adoption"] * s["real_share"] / (1 - s["real_share"])
        for day in range(p["sim"]["days"]):
            mult = s["weekend"] if is_weekend(day) else 1.0
            burst, storm = s["burst_mean"], False
            if rng.random() < s.get("storm_day_prob", 0):
                mult *= s["storm_multiplier"]
                burst, storm = s["storm_burst_mean"], True
            start, length = day * DAY_MIN + a0 * 60, (a1 - a0) * 60
            # false calls: Poisson events, each setting off a burst of calls
            n_events = rng.poisson(false_day * mult / burst)
            for t0, size in zip(start + rng.uniform(0, length, n_events),
                                burst_sizes(rng, n_events, burst)):
                if fx["merge_bursts"] and s["mergeable"] and not storm and size > 1:
                    kept = 1 + rng.binomial(size - 1, 1 - fx["merge_success"])
                    merged += size - kept
                    size = kept
                for t in t0 + rng.uniform(0, s["burst_spread_min"], size):
                    calls.append((t, "machine", name, False, s["critical"]))
            # real emergencies detected by machines: one call each
            n_real = rng.poisson(real_day * mult)
            calls += [(t, "machine", name, True, s["critical"])
                      for t in start + rng.uniform(0, length, n_real)]
    calls.sort()
    return calls, merged


def simulate(p, seed):
    """Run one season. Returns (call log DataFrame, stats dict)."""
    rng = np.random.default_rng(seed)
    env = simpy.Environment()
    fx, hd, hc, cen = p["fixes"], p["handling"], p["human_calls"], p["center"]
    c = cen["dispatchers"] + fx["extra_dispatchers"]
    preemptive = fx["preempt_background"]
    desk = (simpy.PreemptiveResource if preemptive else simpy.PriorityResource)(env, capacity=c)
    log, probes = [], []
    st = {"busy_min": 0.0, "false_min": 0.0, "followups": 0, "verified_away": 0,
          "overflowed": 0, "interruptions": 0}

    def request(priority, preempt=False):
        if preemptive:
            return desk.request(priority=priority, preempt=preempt)
        return desk.request(priority=priority)

    def pausable_in_use():
        return preemptive and any(u.priority == PAUSABLE for u in desk.users)

    def work(minutes, false=False):
        st["busy_min"] += minutes
        if false:
            st["false_min"] += minutes
        yield env.timeout(minutes)

    def background_loop(gap):
        while True:
            yield env.timeout(rng.exponential(gap))
            env.process(background_task())

    def background_task():
        remaining = rng.exponential(cen["background_task_mean_min"])
        pausable = preemptive and rng.random() < fx["pausable_share"]
        prio = PAUSABLE if pausable else ROUTINE
        while remaining > 1e-9:
            with request(prio) as req:
                yield req
                start = env.now
                try:
                    yield env.timeout(remaining)
                    remaining = 0.0
                except simpy.Interrupt:      # a call took this dispatcher (F7)
                    st["interruptions"] += 1
                    remaining -= env.now - start
                    remaining += fx["resume_overhead_min"]
                st["busy_min"] += env.now - start

    def dispatcher_job(minutes):
        with request(ROUTINE) as req:
            yield req
            yield from work(minutes, false=True)

    def later_callbacks():
        """Second callback after a delay; if still unreachable, brief patrol / send a unit."""
        yield env.timeout(hd["retry_delay_min"])
        if not fx["robot_callback"]:
            yield from dispatcher_job(hd["callback_min"])
        if rng.random() < hd["second_callback_reach_prob"]:
            return
        st["followups"] += 1
        yield from dispatcher_job(hd["unreachable_followup_min"])

    def wait_for_seat(req):
        """Wait for a dispatcher. With F8, a call still ringing after
        overflow_after_min is rerouted to a neighbor center if it has a free seat.
        Returns True if the call is answered here, False if rerouted."""
        if not fx["overflow"]:
            yield req
            return True
        yield req | env.timeout(fx["overflow_after_min"])
        if req.triggered:
            return True
        if rng.random() < fx["overflow_available"]:
            return False
        yield req
        return True

    def call_priority(kind, critical):
        if kind == "human":
            return NORMAL
        prio = MACHINE if fx["separate_line"] else NORMAL
        if critical and fx["heart_first"]:
            prio = TOP
        return prio

    def handle(kind, source, real, critical):
        arrive = env.now
        if kind == "machine" and fx["auto_verify"] and not (critical and fx["verify_skip_critical"]):
            yield env.timeout(fx["verify_delay_min"])
            if not real and rng.random() < fx["verify_success"]:
                st["verified_away"] += 1
                return  # owner replied "I'm OK": no dispatcher involved
        reached = True
        with request(call_priority(kind, critical), preempt=pausable_in_use()) as req:
            here = yield from wait_for_seat(req)
            if here:
                answered = env.now
                if kind == "human":
                    yield from work(rng.exponential(hc["service_mean_min"]))
                elif real:
                    yield from work(rng.exponential(hd["real_service_min"]))
                else:
                    first = hd["first_contact_min"] + (0 if fx["robot_callback"] else hd["callback_min"])
                    yield from work(first, false=True)
                    reached = rng.random() < hd["first_callback_reach_prob"]
        if not here:  # rerouted: the neighbor center answers and handles the call
            st["overflowed"] += 1
            yield env.timeout(fx["transfer_min"])
            answered = env.now
        log.append((arrive, kind, source, real, answered - arrive, not here))
        if here and not reached:
            env.process(later_callbacks())

    def probe_loop(per_day):
        """Measures how long a real critical alert WOULD wait, at random times.
        A probe takes no dispatcher time and never interrupts work."""
        while True:
            yield env.timeout(rng.exponential(DAY_MIN / per_day))
            env.process(probe())

    def probe():
        arrive = env.now
        if fx["auto_verify"] and not fx["verify_skip_critical"]:
            yield env.timeout(fx["verify_delay_min"])  # a real victim cannot reply
        if pausable_in_use() and len(desk.users) >= c:
            probes.append(env.now - arrive)            # would interrupt paperwork at once
            return
        with request(call_priority("machine", True)) as req:
            here = yield from wait_for_seat(req)
        if not here:
            yield env.timeout(fx["transfer_min"])
        probes.append(env.now - arrive)

    def source_loop(calls):
        for t, kind, source, real, critical in calls:
            yield env.timeout(t - env.now)
            env.process(handle(kind, source, real, critical))

    calls, st["merged"] = generate_arrivals(p, rng)
    st["machine_false_generated"] = sum(1 for x in calls if x[1] == "machine" and not x[3]) + st["merged"]
    env.process(source_loop(calls))
    env.process(probe_loop(24))
    bg = cen["background_load"]
    if fx["automate_background"]:
        bg *= 1 - fx["automation_reduction"]
    if bg > 0:  # background alone fills `bg` of the ORIGINAL staff's time
        env.process(background_loop(cen["background_task_mean_min"] / (bg * cen["dispatchers"])))
    env.run(until=p["sim"]["days"] * DAY_MIN + p["sim"]["drain_min"])
    st["dispatchers"] = c
    st["probe_waits"] = probes
    df = pd.DataFrame(log, columns=["t", "kind", "source", "real", "wait", "rerouted"])
    return df, st


def summarize(df, st, p):
    days = p["sim"]["days"]
    target = p["center"]["answer_target_min"]
    h0, h1 = p["center"]["peak_hours"]
    day = (df.t // DAY_MIN).astype(int)
    hour = ((df.t % DAY_MIN) // 60).astype(int)
    peak = (day % 7 >= 5) & (hour >= h0) & (hour < h1)
    human = df.kind == "human"
    hp = df[human & peak]
    false_answered = (df.kind == "machine") & ~df.real
    return {
        "human_within_15s": float((df[human].wait <= target).mean()),
        "human_within_15s_peak": float((hp.wait <= target).mean()) if len(hp) else np.nan,
        "human_wait_p95_peak_s": float(hp.wait.quantile(0.95) * 60) if len(hp) else np.nan,
        "human_over_2min_peak": float((hp.wait > 2).mean()) if len(hp) else np.nan,
        "human_wait_max_s": float(df[human].wait.max() * 60),
        "critical_wait_mean_s": float(np.mean(st["probe_waits"]) * 60),
        "critical_wait_p99_s": float(np.quantile(st["probe_waits"], 0.99) * 60),
        "critical_wait_max_s": float(np.max(st["probe_waits"]) * 60),
        "machine_false_per_day": st["machine_false_generated"] / days,
        "false_reaching_desk_per_day": float((false_answered & ~df.rerouted).sum() / days),
        "false_share_of_answered": float(false_answered.mean()),
        "dispatcher_min_on_false_per_day": st["false_min"] / days,
        "followups_per_day": st["followups"] / days,
        "rerouted_per_day": st["overflowed"] / days,
        "merged_per_day": st["merged"] / days,
        "utilization": st["busy_min"] / (st["dispatchers"] * days * DAY_MIN),
    }


if __name__ == "__main__":
    params = load_params()
    for scen in params["scenarios"]:
        q = setting(params, scen, 0.15)
        m = summarize(*simulate(q, 1), q)
        print(scen)
        for k, v in m.items():
            print(f"  {k:32s} {v:8.3f}")

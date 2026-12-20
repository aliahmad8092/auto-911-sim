"""Closed-form estimate of the share of human calls answered within 15 s at
peak, for any center: staffing, background workload, machine-call sources,
bursts, and mitigations F1-F10.

Built from standard queueing approximations, adapted to machine-initiated calls:
  1. Erlang C: probability that every dispatcher is busy.
  2. Non-preemptive priority: calls are served before queued background work.
  3. Allen-Cunneen correction: batch (burst) arrivals and fixed-length tasks
     scale waiting times by (Ca^2 + Cs^2) / 2.
  4. F7, pausable background work: with preemption, calls do not see the
     pausable share of background work (preemptive-priority property).
  5. F8, overflow: a call still waiting after overflow_after_min is answered by
     the neighbor with probability overflow_available; rerouted calls leave the
     local load (solved by fixed-point iteration).
"""
from math import exp

import numpy as np

from analysis.erlang import erlang_c


def peak_rates(p):
    """Average arrival rates (per minute) during weekend peak hours."""
    hc, hd, fx = p["human_calls"], p["handling"], p["fixes"]
    h0, h1 = p["center"]["peak_hours"]
    hours = range(h0, h1)
    w = np.array([0.5] * 7 + [1.3] * 13 + [0.8] * 4)
    w = w / w.mean() if hc["diurnal"] else np.ones(24)
    human = hc["per_day"] * hc["weekend_multiplier"] / 1440 * np.mean([w[h] for h in hours])

    machine = []  # (false rate, real rate, burst mean) per source, per minute
    for name in p["scenarios"][p["scenario"]]:
        s = p["sources"][name]
        a0, a1 = s["hours"]
        share_on = np.mean([a0 <= h < a1 for h in hours])
        storm = 1 + s.get("storm_day_prob", 0) * (s.get("storm_multiplier", 1) - 1)
        per_min = s["weekend"] * storm * p["adoption"] / ((a1 - a0) * 60) * share_on
        false = s["false_per_day_full"] * per_min
        if fx["context_mode"] and s["context"]:
            false *= 1 - fx["context_reduction"]
        if fx["auto_verify"]:
            false *= 1 - fx["verify_success"]
        real = s["false_per_day_full"] * per_min * s["real_share"] / (1 - s["real_share"])
        burst = s["burst_mean"]
        if fx["merge_bursts"] and s["mergeable"] and burst > 1:
            kept = 1 + (burst - 1) * (1 - fx["merge_success"])   # calls left per event
            false *= kept / burst
            burst = kept
        machine.append((false, real, burst))
    return human, machine


def predict_within(p, t=None):
    """Predicted share of human calls answered within t minutes (default 15 s) at peak."""
    hc, hd, fx, cen = p["human_calls"], p["handling"], p["fixes"], p["center"]
    t = cen["answer_target_min"] if t is None else t
    c = cen["dispatchers"] + fx["extra_dispatchers"]
    human, machine = peak_rates(p)

    # jobs: (rate per min, mean minutes, second moment, burst mean, urgent?)
    jobs = [(human, hc["service_mean_min"], 2 * hc["service_mean_min"] ** 2, 1, True)]
    p1, p2 = hd["first_callback_reach_prob"], hd["second_callback_reach_prob"]
    first = hd["first_contact_min"] + (0 if fx["robot_callback"] else hd["callback_min"])
    machine_urgent = not fx["separate_line"]
    for false, real, burst in machine:
        jobs.append((false, first, first**2, burst, machine_urgent))
        if not fx["robot_callback"]:
            jobs.append((false * (1 - p1), hd["callback_min"], hd["callback_min"] ** 2, 1, False))
        f = hd["unreachable_followup_min"]
        jobs.append((false * (1 - p1) * (1 - p2), f, f**2, 1, False))
        r = hd["real_service_min"]
        jobs.append((real, r, 2 * r**2, 1, machine_urgent))
    bg = cen["background_load"] * (1 - fx["automation_reduction"] if fx["automate_background"] else 1)
    if fx["preempt_background"]:          # F7: paused work does not block calls
        bg *= 1 - fx["pausable_share"]
    bg_rate = bg * cen["dispatchers"] / cen["background_task_mean_min"]
    b = cen["background_task_mean_min"]
    jobs.append((bg_rate, b, 2 * b**2, 1, False))

    t0, a = fx["overflow_after_min"], fx["overflow_available"]
    rerouted = 0.0                        # F8: share of calls answered by the neighbor
    for _ in range(30 if fx["overflow"] else 1):
        # rerouted calls leave the local center (calls are the urgent jobs)
        js = [(r * (1 - rerouted) if u else r, m, s2, k, u) for r, m, s2, k, u in jobs]
        lam = sum(j[0] for j in js)
        load = sum(j[0] * j[1] for j in js)           # offered load, in dispatchers
        if load >= c:
            return 0.0
        mean_s = load / lam
        cs2 = sum(j[0] * j[2] for j in js) / lam / mean_s**2 - 1
        ca2 = sum(j[0] * (2 * j[3] - 1) for j in js) / lam   # geometric batches: 2m - 1
        p_busy = erlang_c(c, load)                    # every dispatcher busy
        urgent_load = sum(j[0] * j[1] for j in js if j[4]) / c
        m = mean_s / (c * (1 - urgent_load)) * (ca2 + cs2) / 2
        if fx["overflow"]:
            rerouted = 0.5 * rerouted + 0.5 * a * p_busy * exp(-t0 / m)
    if not fx["overflow"]:
        return 1 - p_busy * exp(-t / m)
    late_here = p_busy * exp(-t / m) * (1 - a) if t > t0 else p_busy * exp(-t / m)
    if t0 + fx["transfer_min"] > t:       # rerouting itself would miss the target
        late_here += a * p_busy * exp(-t0 / m)
    return 1 - late_here

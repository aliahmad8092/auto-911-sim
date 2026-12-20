# When Machines Call for Help

**Simulating how machine-initiated emergency calls from phones, watches and cars load local emergency centers, and which mitigations work**

Smartphones, smartwatches and vehicles now call emergency services on their own when they detect a crash, a fall or a loss of pulse. Many of these calls are false alarms: a skier's fall, a roller-coaster ride, a dropped phone. Each one still takes dispatcher time, and in small centers it competes with the human callers.

This repository contains a discrete-event simulation of one local emergency center (public-safety answering point) that receives human calls together with machine-initiated calls from five sources. It also contains a closed-form estimate of the center's answer rate, and a set of experiments that compare ten mitigations.

> Research model built from public reports. It has not been validated on real call logs and must not be used to run a real dispatch center.

## Research questions

1. At what device-adoption level does a small center fall below the NENA standard (90% of calls answered within 15 s)?
2. Does the *clustering* of false calls (one event setting off several calls) matter, beyond their number?
3. Which mitigations protect human callers without delaying real cardiac alerts?
4. Can a simple formula predict the breaking point without simulation?

## Main findings

All figures refer to the human calls answered within 15 s on weekend daytime, mean of 15–30 independent seasons per setting.

| Finding | Evidence |
| --- | --- |
| A two-dispatcher center at the 90% standard falls to 85–89% as device adoption grows to 30–50%. | E1 |
| Bursts are invisible to the 15-second standard: with the same number of false calls, it moves by about 1 point, while the longest wait in a season grows from 4 to 44 minutes. | E2 |
| Auto-verification ("Are you OK?") reduces load but delays every real cardiac alert by about 30 s, about 5% lower survival. Letting cardiac alerts skip the check removes this cost. | E3 |
| Call-level fixes (F1–F5) recover most of the loss caused by devices but stay at about 90%. Separate queues and cardiac priority have almost no effect, because delays come from busy dispatchers rather than queue order. | E3, E7 |
| Capacity fixes (pausable background work, overflow to a neighbor, background automation) each reach 92–97%. The full software bundle reaches 99.3%, above an additional dispatcher (98%). | E3, E7 |
| The ranking of mitigations holds for background workloads of 20–50%, for 1–3 dispatchers, and for pessimistic values of the capacity assumptions (Bundle B: 96.7% in the pessimistic case). | E6, E7, E8 |
| False cardiac alerts are not a load problem: even 9 per day change the answer rate by about 1 point. | E5 |
| The closed-form formula matches the simulation within 0.48 percentage points on average across 196 settings, including every mitigation. It powers a planning calculator for center managers. | E4 |

## Model

**Callers.** Human calls arrive as a time-varying Poisson process (busier in the daytime and on weekends). Machine-initiated calls come from five sources, each with its own active hours, weekend pattern, share of real emergencies and burst size:

| Source | Active hours | Burst | Notes |
| --- | --- | --- | --- |
| Ski crash/fall detection | 9:00–16:00 | 1 (swept 1–16) | calibrated on the Kita-Alps and Gujo records |
| Roller-coaster crash detection | 10:00–20:00 | 3 | several riders on one train |
| Elderly fall detection | all day | 1 | on by default for Apple Watch owners 55+ |
| Vehicle crash detection | 6:00–22:00 | 1, 2 on storm days | about two thirds false (UK eCall) |
| Cardiac (loss of pulse) | all day | 1 | life-critical |

**Town types.** A *ski town* (ski, elderly falls, vehicles, cardiac) and a *park town* (roller coaster, elderly falls, vehicles, cardiac). These are representative configurations, not specific places.

**Center.** Dispatchers answer calls, place callbacks to unreachable devices, brief ski patrol or send a unit when a device stays unreachable, and spend a share of their time on background work (radio, records, non-emergency lines). Calls are served before queued background work, but a task in progress is not interrupted unless F7 is active.

**Metrics.** Share of human calls answered within 15 s, share waiting over 2 minutes, longest wait in a season, wait of a real cardiac alert (measured by zero-duration probe calls), and dispatcher minutes spent on false calls.

### Mitigations

| Code | Mitigation | Mechanism |
| --- | --- | --- |
| F1 | Auto-verification | The device asks "Are you OK?" and waits 30 s before calling; 60% of false calls are cancelled. |
| F1* | Smart verification | As F1, but cardiac alerts skip the check. |
| F2 | Automated callback | Software places the callbacks to unreachable devices. |
| F3 | Context suppression | A ski or theme-park mode silences 70% of false calls from those sources. |
| F4 | Separate machine queue | Human callers are served before machine calls. |
| F5 | Cardiac priority | Cardiac alerts are served before all other calls. |
| F6 | Additional dispatcher | One more seat on duty. |
| F7 | Pausable background work | An incoming call interrupts paperwork (50% of background tasks are pausable). |
| F8 | Overflow to a neighbor center | A call still ringing after 6 s is rerouted if the neighbor has a free seat (70%). |
| F9 | Burst merging | Follow-on calls from the same place within a burst are linked to one incident (80%). |
| F10 | Background automation | Automated logging and status updates remove 33% of background workload. |
| Bundle A | F1–F5 | |
| Bundle B | F1*, F2–F5, F7–F10 | All software and procedural mitigations; no hiring. |

### Closed-form estimate

`analysis/burst_formula.py` adapts standard queueing approximations to machine-initiated calls: Erlang C for the probability that all dispatchers are busy, a non-preemptive priority correction, and the Allen–Cunneen factor (Ca² + Cs²)/2 with Ca² = 2m − 1 for geometric bursts of mean size m. It covers staffing, background workload, all sources, bursts and all ten mitigations: F7 removes the pausable share of background work from what calls see (the preemptive-priority property), and F8 is solved as a fixed point in which calls still waiting after the ring time are rerouted with the neighbor's availability.

## Data sources

| Input | Source |
| --- | --- |
| Ski false calls: 134 of 919 calls in 39 days | Kita-Alps police, Nagano Prefecture, Japan (press reports, 2023) |
| Ski false calls: 135 of 351 calls | Gujo fire department, Gifu Prefecture, Japan (press reports, 2023) |
| 71 automatic calls in one weekend; 4 of 11 sent to ski patrol | Summit County 911, Colorado, USA (press reports, 2023) |
| 12 roller-coaster calls in three weeks | Warren County 911, Ohio, USA (press reports, 2022) |
| About two thirds of eCalls false | RAC, United Kingdom (2024) |
| 55% of automatic eCalls unnecessary | Emergency Response Centre Agency, Finland |
| eCalls rising from 421,000 to 658,000 (2021–2023) | European Emergency Number Association (EENA) |
| Fall detection on by default for users 55+ | Apple, Apple Watch user documentation |
| 90% of calls answered within 15 s | NENA Call Processing Standard (NENA-STA-020) |
| About 25% dispatcher vacancies | IAED and industry staffing surveys |
| Median dispatcher wage $50,730 | U.S. Bureau of Labor Statistics |
| Cardiac-arrest survival falls about 10% per minute | Larsen et al., *Annals of Emergency Medicine*, 1993 |

Values that are not available in public sources (background workload, handling times, F7–F10 effectiveness) are marked `ASSUMPTION` in `config/` and are swept in E6 and E8.

## Repository layout

```
config/
  baseline.yaml          single-source (ski) inputs, used for validation, calibration and E0
  multi_source.yaml      five sources, two town types, mitigations F1-F10
sim/
  baseline.py            single-source discrete-event model
  multi_source.py        multi-source model with bursts, mitigations and cardiac probes
analysis/
  erlang.py              exact M/M/c (Erlang C) formulas
  burst_formula.py       closed-form estimate of the 15-second answer rate
experiments/
  run.py                 command-line entry point for every experiment
  baseline.py            validation, calibration, E0
  multi_source.py        E1-E8
  common.py              paths and helpers
notebooks/
  reproduce_on_colab.ipynb   runs everything on Google Colab
tool/
  index.html             planning calculator for center managers (open in any browser)
results/
  figures/               all figures
  tables/                summary tables (CSV)
  raw/                   per-seed results (CSV)
```

## Reproducing the results

Requirements: Python 3.10 or newer.

```
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m experiments.run all      # about 45 minutes on 2 CPU cores
```

Or run single experiments from the project root:

| Command | Question | Output |
| --- | --- | --- |
| `python -m experiments.run validate` | Does the simulator match Erlang C exactly? | `fig_validation.png` |
| `python -m experiments.run calibrate` | Does it reproduce the Kita-Alps record? | `calibration.csv` |
| `python -m experiments.run e0` | Single-source baseline: adoption × dispatchers | `fig_e0_baseline.png` |
| `python -m experiments.run e1` | Breaking points in the two town types | `fig_e1_breaking_points.png` |
| `python -m experiments.run e2` | Does clustering of false calls matter? | `fig_e2_bursts.png` |
| `python -m experiments.run e3` | Which mitigations work? | `fig_e3_mitigations.png` |
| `python -m experiments.run e4` | Formula vs simulation (after e1, e2, e3, e7) | `fig_e4_formula.png` |
| `python -m experiments.run e5` | How many false cardiac alerts can a center absorb? | `fig_e5_cardiac.png` |
| `python -m experiments.run e6` | Sensitivity to background workload | `fig_e6_background_sensitivity.png` |
| `python -m experiments.run e7` | Robustness to staffing level (after e3) | `fig_e7_staffing.png` |
| `python -m experiments.run e8` | Sensitivity of F7, F8, F10 to their assumptions | `fig_e8_capacity_assumptions.png` |

To run on Google Colab, open `notebooks/reproduce_on_colab.ipynb`, upload the project as a zip file and run the cells in order.

Quick checks: `python -m sim.baseline` and `python -m sim.multi_source` simulate one season and print its metrics.

## Planning calculator

`tool/index.html` turns the closed-form estimate into a tool for center managers. It is one self-contained web page: open it in any browser, with no installation and no data leaving the computer.

1. Choose the example closest to the town (ski area, theme park, mixed) and replace the numbers with the center's own: dispatchers, daily calls, handling time, time on other work, and automatic calls per source.
2. Read the share of callers answered within the target time during the busy period, and how far it is from the target.
3. Switch mitigations on and off; each shows its gain when used alone and who has to act (the center, device makers, a neighbor center).
4. Drag the growth slider to see when the center falls below the target as devices spread.
5. Use the suggested smallest set of mitigations that reaches the target, and copy a text summary for a report.

The calculator uses the same formula as `analysis/burst_formula.py`; the two agree to machine precision.

## Validation

- **Erlang C.** With machine calls and background work switched off, mean waits differ from the exact M/M/c result by 1.2–3.4% for 1–3 dispatchers at 70% load.
- **Calibration.** Default inputs give 24.8 calls per day and a 14.5% false share, against 23.6 and 14.6% in the Kita-Alps record.
- **Closed-form estimate.** Mean absolute error 0.48 points (largest 2.0) against the simulation over 196 settings covering both town types, 1–3 dispatchers, burst sizes 1–16 and all mitigations (E4).

## Limitations

- Input values come from press reports and public statistics, not from call logs of a single center.
- Background workload and the effectiveness of F7–F10 are assumptions. E6 and E8 show how results change across plausible ranges.
- F8 shifts about 3 calls per day to the neighbor center. Its cost to the neighbor is not modeled.
- The model covers the local answering point only, not field response or secondary centers.

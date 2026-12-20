"""Run one experiment, or all of them, from the project root:

    python -m experiments.run validate    simulator vs Erlang C              (~10 s)
    python -m experiments.run calibrate   reproduce the Kita-Alps record     (~10 s)
    python -m experiments.run e0          single-source baseline             (~3 min)
    python -m experiments.run e1          breaking points, two town types    (~5 min)
    python -m experiments.run e2          burst structure                    (~3 min)
    python -m experiments.run e3          mitigations F1-F10 and bundles     (~6 min)
    python -m experiments.run e4          formula vs simulation (after e1, e2, e3, e7)
    python -m experiments.run e5          false cardiac alerts               (~1 min)
    python -m experiments.run e6          background-workload sensitivity    (~4 min)
    python -m experiments.run e7          staffing robustness (after e3)     (~5 min)
    python -m experiments.run e8          capacity-mitigation assumptions    (~2 min)
    python -m experiments.run all         everything, in order

Times are for 2 CPU cores. Outputs go to results/figures, results/tables, results/raw.
"""
import sys
import time

from experiments import baseline, multi_source
from experiments.common import ensure_dirs

EXPERIMENTS = {
    "validate": baseline.validate,
    "calibrate": baseline.calibrate,
    "e0": baseline.e0,
    "e1": multi_source.e1,
    "e2": multi_source.e2,
    "e3": multi_source.e3,
    "e5": multi_source.e5,
    "e6": multi_source.e6,
    "e7": multi_source.e7,
    "e8": multi_source.e8,
    "e4": multi_source.e4,
}

if __name__ == "__main__":
    names = sys.argv[1:]
    if names == ["all"]:
        names = list(EXPERIMENTS)
    if not names or any(n not in EXPERIMENTS for n in names):
        sys.exit(__doc__)
    ensure_dirs()
    for name in names:
        print(f"\n=== {name} ===")
        t0 = time.time()
        EXPERIMENTS[name]()
        print(f"[{name} finished in {time.time() - t0:.0f} s]")

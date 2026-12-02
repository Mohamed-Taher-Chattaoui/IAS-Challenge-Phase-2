#!/usr/bin/env python3
"""
SmartPredict - benchmark on 100 different simulated conditions.

For EACH condition (its own random "motor"):
    1. generate a 5-minute healthy baseline (3 load levels, ambient drift, sensor noise)
    2. calibrate the rule thresholds from it   (monitor.calibrate - the real code)
    3. train the Isolation Forest from it       (iforest.train     - the real code)
    4. generate a 4-minute test run, either HEALTHY (normal load changes) or FAULTY
       (one of 8 fault types, random severity 0.3-1.0, random onset and ramp time)
    5. replay it through monitor.Monitor and record what each system did:
         - rules only
         - Isolation Forest only
         - both combined (what monitor.py --model does)

Definitions
    Alert episode : the state rises from NORMAL to WARNING or higher.
    TP            : a faulty run where the system alerts at or after the fault onset.
    FN            : a faulty run where it never does.
    FP            : an alert episode in a healthy run, or before the fault onset in a faulty run.
    Precision     : TP / (TP + FP)        Recall: TP / (number of faulty runs)

Everything is seeded, so the same command always gives the same numbers.

Usage:
    python benchmark.py                      # 100 runs (50 faulty, 50 healthy) + 20 stress runs
    python benchmark.py --runs 40 --stress 0 # quick check
"""
import argparse
import contextlib
import csv
import io
import json
import math
import os
import random
import statistics
import sys
import tempfile
import time

import monitor
import iforest
from iforest import AnomalyDetector

RUN_LEN = 240          # seconds of test data per run
BASE_LEN = 300         # seconds of healthy baseline per condition
FAULT_TYPES = ["imbalance", "loose_mount", "bearing_wear", "overload",
               "jam", "belt_slip", "cooling_fault", "subtle_drift"]
EXPECTED_DIAG = {      # which rule diagnoses count as correct for each fault
    "imbalance": ("Mechanical fault",), "loose_mount": ("Mechanical fault",),
    "bearing_wear": ("Mechanical fault",), "overload": ("Overload",),
    "jam": ("Jam or stall",), "belt_slip": ("Speed drop",),
    "cooling_fault": ("Overheating",), "subtle_drift": ("",),   # anything counts
}


# ------------------------------------------------------------------ simulated motor
def make_condition(rng):
    return {
        "rms0": rng.uniform(0.02, 0.08),          # healthy vibration at full load (g)
        "rpm0": rng.uniform(1400, 1490),
        "i0": rng.uniform(1.5, 4.0),              # current at full load (A)
        "amb0": rng.uniform(25, 40),              # ambient temperature (C)
        "rise": rng.uniform(6, 14),               # temperature rise at full load (C)
        "noise": rng.uniform(0.5, 3.0),           # sensor/process noise multiplier
        "amb_amp": rng.uniform(0.3, 2.5),         # ambient drift amplitude (C)
        "amb_period": rng.uniform(300, 900),
        "amb_ph": rng.uniform(0, 2 * math.pi),
    }


def apply_fault(name, sig, s, r, rng):
    """s = severity (0.3-1.0), r = ramp progress (0-1)."""
    if name == "imbalance":
        sig["rms_g"] *= 1 + 4.0 * s * r
    elif name == "loose_mount":
        sig["rms_g"] *= (1 + 2.5 * s * r) * (1 + rng.gauss(0, 0.2 * s * r))
    elif name == "bearing_wear":
        sig["rms_g"] *= 1 + 1.5 * s * r
        sig["temp_c"] += 8.0 * s * r
    elif name == "overload":
        sig["current_a"] *= 1 + 0.8 * s * r
        sig["rpm"] *= 1 - 0.04 * s * r
        sig["temp_c"] += 10.0 * s * r
    elif name == "jam":
        sig["current_a"] *= 1 + 2.0 * s * r
        sig["rpm"] *= 1 - 0.7 * s * r
        sig["rms_g"] *= 1 + 0.5 * s * r
    elif name == "belt_slip":
        sig["rpm"] *= 1 - 0.25 * s * r
    elif name == "cooling_fault":
        sig["temp_c"] += 25.0 * s * r
    elif name == "subtle_drift":      # every signal moves a little, none enough for its own threshold
        sig["rms_g"] *= 1 + 0.25 * s * r
        sig["current_a"] *= 1 + 0.06 * s * r
        sig["rpm"] *= 1 - 0.01 * s * r
        sig["temp_c"] += 2.0 * s * r


def gen_series(cond, loads, rng, fault=None):
    """One message per second. fault = (name, severity, onset_s, ramp_s) or None."""
    n = len(loads)
    temp_state = cond["amb0"] + cond["amb_amp"] * math.sin(cond["amb_ph"]) + cond["rise"] * loads[0]
    out = []
    for t in range(n):
        L = loads[t]
        amb = cond["amb0"] + cond["amb_amp"] * math.sin(2 * math.pi * t / cond["amb_period"] + cond["amb_ph"])
        temp_state += (amb + cond["rise"] * L - temp_state) / 60.0      # thermal lag, 60 s
        k = cond["noise"]
        sig = {
            "rms_g": cond["rms0"] * (0.8 + 0.2 * L) * (1 + rng.gauss(0, 0.08 * k)),
            "temp_c": temp_state + rng.gauss(0, 0.1 * k),
            "current_a": cond["i0"] * L * (1 + rng.gauss(0, 0.015 * k)),
            "rpm": cond["rpm0"] * (1 - 0.02 * (L - 0.7)) + rng.gauss(0, 3 * k),
        }
        if fault:
            name, sev, onset, ramp = fault
            r = 0.0 if t < onset else min(1.0, (t - onset + 1) / ramp)
            if r > 0:
                apply_fault(name, sig, sev, r, rng)
        out.append({"t": t * 1000, "rms_g": round(max(sig["rms_g"], 0), 4),
                    "temp_c": round(sig["temp_c"], 2), "current_a": round(max(sig["current_a"], 0), 2),
                    "rpm": round(max(sig["rpm"], 0))})
    return out


def baseline_loads(rng):
    levels = [0.7, 1.0, 1.15]
    rng.shuffle(levels)
    return [L for L in levels for _ in range(BASE_LEN // 3)]


def step_loads(n, rng, lo=0.7, hi=1.15, plateau=None):
    """Normal operation: the load changes every 40-90 s. plateau=(level, start, length) forces a stretch."""
    loads = []
    while len(loads) < n:
        loads += [rng.uniform(lo, hi)] * rng.randint(40, 90)
    loads = loads[:n]
    if plateau:
        level, start, length = plateau
        for i in range(start, min(n, start + length)):
            loads[i] = level
    return loads


# ------------------------------------------------------------------ one condition
def episodes(states):
    eps, prev = [], 0
    for i, s in enumerate(states):
        if s >= 1 and prev < 1:
            eps.append(i)
        prev = s
    return eps


def judge(states, onset):
    """Returns dict for one system on one run."""
    eps = episodes(states)
    if onset is None:
        return {"fp": len(eps), "detected": None, "latency": None, "first": None}
    fp = sum(1 for e in eps if e < onset)
    first = next((i for i in range(onset, len(states)) if states[i] >= 1), None)
    return {"fp": fp, "detected": first is not None,
            "latency": None if first is None else first - onset, "first": first}


@contextlib.contextmanager
def quiet():
    with contextlib.redirect_stdout(io.StringIO()):
        yield


def run_condition(job):
    idx, kind = job                       # kind: "faulty" | "healthy" | "stress"
    rng = random.Random(10_000 + idx)
    cond = make_condition(rng)

    base = gen_series(cond, baseline_loads(rng), rng)

    with tempfile.TemporaryDirectory() as d:
        # rule thresholds from the baseline (real calibrate code)
        samples = {k: [m[k] for m in base] for k in monitor.CAL_RULES}
        th_path = os.path.join(d, "th.json")
        with quiet():
            monitor.calibrate(samples, [m["rpm"] for m in base], th_path)
        with open(th_path) as f:
            th = json.load(f)
        # Isolation Forest from the baseline (real train code)
        csv_path = os.path.join(d, "baseline.csv")
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["pc_time", "esp_t_ms", "rms_g", "temp_c", "current_a", "rpm"])
            for m in base:
                w.writerow(["", m["t"], m["rms_g"], m["temp_c"], m["current_a"], m["rpm"]])
        model_path = os.path.join(d, "model.joblib")
        with quiet():
            iforest.train([csv_path], model_path, seed=idx)
        det = AnomalyDetector.load(model_path)

    # test run
    fault, onset = None, None
    if kind == "faulty":
        name = FAULT_TYPES[(idx // 2) % len(FAULT_TYPES)]
        sev = rng.uniform(0.3, 1.0)
        onset = rng.randint(90, 150)
        ramp = rng.randint(30, 90) if name == "cooling_fault" else rng.randint(5, 40)
        fault = (name, sev, onset, ramp)
        loads = step_loads(RUN_LEN, rng)
    elif kind == "stress":
        loads = step_loads(RUN_LEN, rng, plateau=(1.3, rng.randint(60, 120), 60))   # load never seen in training
    else:
        loads = step_loads(RUN_LEN, rng)
    test = gen_series(cond, loads, rng, fault)

    mon = monitor.Monitor(th, 3, 5, det)
    rules_s, if_s, both_s, diags = [], [], [], []
    if_scores = []
    for msg in test:
        overall, diag, states, _ = mon.process(msg)
        rules_s.append(max([v for k, v in states.items() if k != "anomaly"] or [0]))
        if_s.append(states.get("anomaly", 0))
        both_s.append(overall)
        diags.append(diag)
        if mon.last_score is not None:
            if_scores.append(mon.last_score)

    res = {"idx": idx, "kind": kind, "fault": fault[0] if fault else "",
           "severity": round(fault[1], 2) if fault else "", "onset": onset if onset is not None else "",
           "noise": round(cond["noise"], 2), "rms0": round(cond["rms0"], 3), "i0": round(cond["i0"], 2),
           "pre_onset_s": onset if onset is not None else RUN_LEN,
           "if_warn": det.warn, "if_alarm": det.alarm,
           "if_max": round(max(if_scores), 4) if if_scores else "",
           "if_p99": round(sorted(if_scores)[max(0, int(0.99 * (len(if_scores) - 1)))], 4)
           if if_scores else ""}
    for name, series in (("rules", rules_s), ("iforest", if_s), ("both", both_s)):
        j = judge(series, onset)
        res[f"{name}_fp"] = j["fp"]
        res[f"{name}_detected"] = "" if j["detected"] is None else int(j["detected"])
        res[f"{name}_latency"] = "" if j["latency"] is None else j["latency"]
        if name in ("rules", "both") and j["first"] is not None:
            k = min(j["first"] + 15, RUN_LEN - 1)       # diagnosis once it has settled
            res[f"{name}_diag"] = diags[k]
        else:
            res[f"{name}_diag"] = ""
    return res


# ------------------------------------------------------------------ statistics
def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (100 * (c - h), 100 * (c + h))


def summarise(rows, systems=("rules", "iforest", "both")):
    faulty = [r for r in rows if r["kind"] == "faulty"]
    healthy = [r for r in rows if r["kind"] == "healthy"]
    healthy_seconds = sum(r["pre_onset_s"] for r in rows if r["kind"] in ("healthy", "faulty"))
    print(f"\nRuns: {len(rows)}  (faulty: {len(faulty)}, healthy: {len(healthy)})")
    print(f"Healthy operating time scored: {healthy_seconds / 3600:.1f} h\n")
    print(f"{'system':<12}{'TP':>4}{'FN':>4}{'FP':>4}{'precision':>11}{'95% CI':>16}{'recall':>9}{'F1':>7}"
          f"{'healthy runs w/ false alarm':>29}{'false alarms/h':>16}{'median latency':>16}")
    out = {}
    for s in systems:
        tp = sum(1 for r in faulty if r[f"{s}_detected"] == 1)
        fn = len(faulty) - tp
        fp = sum(r[f"{s}_fp"] for r in rows)
        prec = 100 * tp / (tp + fp) if tp + fp else float("nan")
        rec = 100 * tp / len(faulty) if faulty else float("nan")
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else float("nan")
        lo, hi = wilson(tp, tp + fp)
        hfa = sum(1 for r in healthy if r[f"{s}_fp"] > 0)
        lat = [r[f"{s}_latency"] for r in faulty if r[f"{s}_detected"] == 1]
        med = statistics.median(lat) if lat else float("nan")
        print(f"{s:<12}{tp:>4}{fn:>4}{fp:>4}{prec:>10.1f}%{f'[{lo:.1f}, {hi:.1f}]':>16}{rec:>8.1f}%{f1:>7.1f}"
              f"{f'{hfa}/{len(healthy)}':>29}{fp / (healthy_seconds / 3600):>16.1f}{med:>14.0f} s")
        out[s] = (tp, fn, fp, prec, rec)
    print("\nRecall by fault type (detected / total):")
    print(f"{'fault':<15}" + "".join(f"{s:>12}" for s in systems))
    for ft in FAULT_TYPES:
        sub = [r for r in faulty if r["fault"] == ft]
        print(f"{ft:<15}" + "".join(
            f"{sum(1 for r in sub if r[f'{s}_detected'] == 1)}/{len(sub)}".rjust(12) for s in systems))
    # diagnosis correctness (rule table), among detected faults
    for s in ("rules", "both"):
        ok = tot = 0
        for r in faulty:
            if r[f"{s}_detected"] == 1:
                tot += 1
                d = r[f"{s}_diag"]
                if any(d.startswith(e) for e in EXPECTED_DIAG[r["fault"]]) or r["fault"] == "subtle_drift":
                    ok += 1
        if tot:
            print(f"\nDiagnosis correct ({s}, 15 s after first alert): {ok}/{tot} = {100 * ok / tot:.1f}%")
    return out


def _coerce(r):
    """CSV values come back as text: restore the integer fields."""
    for k, v in r.items():
        if v != "" and (k.endswith(("_fp", "_detected", "_latency")) or k in ("idx", "pre_onset_s", "onset")):
            r[k] = int(v)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=100, help="conditions (half faulty, half healthy)")
    ap.add_argument("--stress", type=int, default=20, help="extra healthy runs at an unseen load")
    ap.add_argument("--out", default="benchmark_results.csv")
    ap.add_argument("--max-seconds", type=float, default=0,
                    help="stop after this many seconds; run the same command again to resume")
    args = ap.parse_args()

    jobs = [(i, "faulty" if i % 2 == 0 else "healthy") for i in range(args.runs)]
    jobs += [(1000 + i, "stress") for i in range(args.stress)]

    rows = []
    if os.path.exists(args.out):                       # resume: keep what is already done
        with open(args.out, newline="") as f:
            rows = [_coerce(r) for r in csv.DictReader(f)]
    done = {r["idx"] for r in rows}

    t0 = time.time()
    for job in jobs:
        if job[0] in done:
            continue
        if args.max_seconds and time.time() - t0 > args.max_seconds:
            break
        row = run_condition(job)
        new_file = not os.path.exists(args.out)
        with open(args.out, "a", newline="") as f:    # saved after every run
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            if new_file:
                w.writeheader()
            w.writerow(row)
        rows.append(row)
        if len(rows) % 10 == 0:
            print(f"  {len(rows)}/{len(jobs)} done", flush=True)

    if len(rows) < len(jobs):
        print(f"Stopped at {len(rows)}/{len(jobs)} runs. Run the same command again to continue.")
        return

    main_rows = [r for r in rows if r["kind"] != "stress"]
    print("\n================ MAIN BENCHMARK ================")
    summarise(main_rows)
    stress = [r for r in rows if r["kind"] == "stress"]
    if stress:
        print("\n============ STRESS: normal operation at a load never seen in training ============")
        for s in ("rules", "iforest", "both"):
            n_fa = sum(1 for r in stress if r[f"{s}_fp"] > 0)
            print(f"{s:<10} false alarm in {n_fa}/{len(stress)} healthy runs "
                  f"({100 * n_fa / len(stress):.0f}%), {sum(r[f'{s}_fp'] for r in stress)} alert episodes")
    print(f"\nPer-run results saved to {args.out}")


if __name__ == "__main__":
    main()

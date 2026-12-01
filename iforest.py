#!/usr/bin/env python3
"""
SmartPredict - Isolation Forest anomaly detector.

An Isolation Forest learns what a HEALTHY motor looks like from baseline recordings and
gives every new reading an anomaly score. Readings that are easy to "isolate" from the
healthy data (unusual vibration, temperature, current or speed, alone or in combination)
get a high score. It needs no fault examples, which is why it suits this project: you can
record a healthy motor, but you cannot wait for real failures.

It does not replace the rule table in monitor.py. The rules explain KNOWN failure modes;
the forest catches UNUSUAL patterns, including combinations of small changes that no single
threshold would flag. monitor.py combines both.

Install:
    pip install scikit-learn numpy        (joblib is installed with scikit-learn)

Workflow (automatic): monitor.py does all of this for you.
    python monitor.py --calibrate 300     # records a healthy baseline, builds thresholds.json AND model.joblib
    python monitor.py                     # live monitoring in COMBINED mode (rules + this forest)

Workflow (manual, for finer control):
    1. Record healthy runs with monitor.py:      python monitor.py --label baseline --rules-only
       (ideally 5+ minutes, motor running normally, ideally under different loads)
    2. Train:        python iforest.py train --data runs/baseline_*.csv --out model.joblib
    3. Check on recorded fault runs (offline):
                     python iforest.py eval --model model.joblib --data runs/imbalance_*.csv

Only load model files that you trained yourself (they are Python pickles).
"""
import argparse
import csv
import glob
import math
import statistics
import sys
from collections import deque

import numpy as np

SIGNALS_ALL = ["rms_g", "temp_c", "current_a", "rpm"]
WINDOW = 5                 # seconds of history used to build each feature vector
MARGIN_WARN = 0.03         # warning threshold = healthy reference score + this
MARGIN_ALARM = 0.10        # alarm threshold   = healthy reference score + this
MIN_WINDOWS = 60           # refuse to train on less than about one minute of data


class FeatureWindow:
    """Turns the 1 Hz message stream into smoothed feature vectors.

    Features per signal: rolling mean over the last WINDOW samples; for vibration also the
    rolling standard deviation. Smoothing makes the score stable, so one noisy reading
    does not look like a fault.
    """

    def __init__(self, signals, win=WINDOW):
        self.signals = list(signals)
        self.win = win
        self.buf = {s: deque(maxlen=win) for s in self.signals}

    @property
    def names(self):
        names = []
        for s in self.signals:
            names.append(f"{s}_mean")
            if s == "rms_g":
                names.append("rms_g_std")
        return names

    def reset(self):
        for b in self.buf.values():
            b.clear()

    def update(self, msg):
        """Add one message. Returns a feature list, or None until enough valid history exists."""
        vals = {}
        for s in self.signals:
            v = msg.get(s)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                return None                      # incomplete sample: ignore it entirely
            vals[s] = float(v)
        for s, v in vals.items():
            self.buf[s].append(v)
        if any(len(b) < self.win for b in self.buf.values()):
            return None
        feats = []
        for s in self.signals:
            b = self.buf[s]
            feats.append(sum(b) / len(b))
            if s == "rms_g":
                feats.append(statistics.pstdev(b))
        return feats


class AnomalyDetector:
    """Loads a trained model and scores live messages. Higher score = more unusual."""

    def __init__(self, bundle):
        self.model = bundle["model"]
        self.signals = bundle["signals"]
        self.win = bundle["win"]
        self.mean = np.array(bundle["mean"])
        self.std = np.array(bundle["std"])
        self.warn = bundle["warn"]
        self.alarm = bundle["alarm"]
        self.fw = FeatureWindow(self.signals, self.win)
        self.names = self.fw.names

    @classmethod
    def load(cls, path):
        import joblib
        return cls(joblib.load(path))

    def score(self, msg):
        """Returns (anomaly_score, reason) or None while the feature window is still filling."""
        feats = self.fw.update(msg)
        if feats is None:
            return None
        x = np.array([feats])
        s = float(-self.model.score_samples(x)[0])
        z = (x[0] - self.mean) / self.std
        i = int(np.argmax(np.abs(z)))
        return s, f"{self.names[i]} {z[i]:+.1f} sigma from healthy"


# ------------------------------------------------------------------ data loading
def _expand(patterns):
    paths = []
    for p in patterns:
        found = sorted(glob.glob(p))
        paths.extend(found if found else [p])   # Windows shells do not expand * themselves
    return [p for p in paths if not p.endswith("_events.csv")]


def _read_csv(path):
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            msg = {}
            for s in SIGNALS_ALL:
                try:
                    msg[s] = float(r[s]) if r.get(s) not in (None, "") else None
                except ValueError:
                    msg[s] = None
            rows.append(msg)
    return rows


def _choose_signals(all_rows):
    """Use the signals that are present in at least 80 % of the recorded rows."""
    chosen = []
    for s in SIGNALS_ALL:
        have = sum(1 for r in all_rows if r.get(s) is not None)
        if all_rows and have / len(all_rows) >= 0.8:
            chosen.append(s)
    return chosen


def _features_from_rows(rows, signals, win):
    fw = FeatureWindow(signals, win)
    out = []
    for msg in rows:
        f = fw.update(msg)
        if f is not None:
            out.append(f)
    return out


# ------------------------------------------------------------------ training
def train(patterns, out_path, trees=200, win=WINDOW, seed=0):
    from sklearn.ensemble import IsolationForest
    import joblib

    paths = _expand(patterns)
    files = [(p, _read_csv(p)) for p in paths]
    all_rows = [r for _, rows in files for r in rows]
    signals = _choose_signals(all_rows)
    if not signals:
        sys.exit("No usable signals found in the CSV files. Record a baseline with monitor.py first.")

    fw_names = FeatureWindow(signals, win).names
    X_train, X_val = [], []
    for p, rows in files:
        feats = _features_from_rows(rows, signals, win)
        cut = int(len(feats) * 0.7)              # time-ordered split: first 70 % fit, last 30 % check
        X_train.extend(feats[:cut])
        X_val.extend(feats[cut:])
    X_all = np.array(X_train + X_val)
    if len(X_all) < MIN_WINDOWS:
        sys.exit(f"Only {len(X_all)} usable windows. Record at least {MIN_WINDOWS} seconds "
                 f"(ideally 5+ minutes) of healthy running.")
    X_train, X_val = np.array(X_train), np.array(X_val)

    def make():
        return IsolationForest(n_estimators=trees, max_samples="auto",
                               contamination="auto", random_state=seed)

    # 1) honest estimate of healthy scores: fit on the first part, score the unseen last part
    check = make().fit(X_train)
    s_train = -check.score_samples(X_train)
    s_val = -check.score_samples(X_val) if len(X_val) else s_train
    reference = max(float(np.percentile(s_train, 99)), float(np.max(s_val)))

    # 2) final model: fit on everything
    final = make().fit(X_all)
    s_all = -final.score_samples(X_all)
    reference = max(reference, float(np.percentile(s_all, 99.5)))
    warn, alarm = reference + MARGIN_WARN, reference + MARGIN_ALARM

    mean = X_all.mean(axis=0)
    std = np.maximum(X_all.std(axis=0), np.maximum(1e-3 * np.abs(mean), 1e-9))

    bundle = {"model": final, "signals": signals, "win": win, "mean": mean.tolist(),
              "std": std.tolist(), "warn": round(warn, 4), "alarm": round(alarm, 4)}
    joblib.dump(bundle, out_path)

    print(f"Trained on {len(X_all)} healthy windows from {len(paths)} file(s)")
    print(f"Signals: {signals}")
    print(f"Features: {fw_names}")
    print(f"Healthy score: median={np.median(s_all):.3f}  p99={np.percentile(s_all, 99):.3f}  "
          f"max={s_all.max():.3f}  (held-out max={np.max(s_val):.3f})")
    print(f"Thresholds: warn={bundle['warn']}  alarm={bundle['alarm']}")
    print(f"Saved model to {out_path}")


# ------------------------------------------------------------------ offline evaluation
def evaluate(model_path, patterns, n=3):
    """Replay recorded CSV runs through the detector with the same persistence rule as monitor.py."""
    from monitor import SignalTracker

    paths = _expand(patterns)
    for p in paths:
        det = AnomalyDetector.load(model_path)
        trk = SignalTracker(det.warn, det.alarm, n, max(1, 5 - (det.win - 1)))
        scores, first_warn, first_alarm = [], None, None
        for i, msg in enumerate(_read_csv(p)):
            res = det.score(msg)
            if res is None:
                continue
            scores.append(res[0])
            st = trk.update(res[0])
            if st >= 1 and first_warn is None:
                first_warn = (i, res[1])
            if st >= 2 and first_alarm is None:
                first_alarm = i
        if not scores:
            print(f"{p}: no scoreable windows")
            continue
        a = np.array(scores)
        print(f"{p}")
        print(f"  windows={len(a)}  score median={np.median(a):.3f} max={a.max():.3f}  "
              f">=warn: {100 * np.mean(a >= det.warn):.0f}%  >=alarm: {100 * np.mean(a >= det.alarm):.0f}%")
        print("  first WARNING : " + (f"row {first_warn[0]} ({first_warn[1]})" if first_warn else "never"))
        print("  first ALARM   : " + (f"row {first_alarm}" if first_alarm is not None else "never"))


def main():
    ap = argparse.ArgumentParser(description="SmartPredict Isolation Forest")
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="train on healthy baseline CSV files")
    t.add_argument("--data", nargs="+", required=True, help="baseline CSV files (wildcards ok)")
    t.add_argument("--out", default="model.joblib")
    t.add_argument("--trees", type=int, default=200)
    t.add_argument("--win", type=int, default=WINDOW, help="seconds of history per feature vector")

    e = sub.add_parser("eval", help="replay recorded runs through a trained model")
    e.add_argument("--model", default="model.joblib")
    e.add_argument("--data", nargs="+", required=True)
    e.add_argument("--n", type=int, default=3, help="persistence: consecutive abnormal windows")

    args = ap.parse_args()
    if args.cmd == "train":
        train(args.data, args.out, args.trees, args.win)
    else:
        evaluate(args.model, args.data, args.n)


if __name__ == "__main__":
    main()

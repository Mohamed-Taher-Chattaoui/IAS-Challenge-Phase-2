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

Implementation notes (v2)
    - Thresholds are calibrated from OUT-OF-FOLD healthy scores (K contiguous folds), so
      every score used for calibration comes from a model that never saw that window.
    - The warning/alarm margins are fractions of the healthy score spread (IQR), not
      absolute constants, so they carry across machines and tree counts.
    - The thresholds are raised until the same persistence rule used by monitor.py
      produces no false episode on the held-out baseline.
    - Features include a load-normalised current residual: current predicted from the
      operating point (vibration, speed, temperature). A normal load change moves current
      and the operating point together (residual ~ 0); an overload moves current alone
      (residual large).
    - A sensor that drops out for a sample or two is held; a longer gap invalidates the
      window instead of silently freezing the detector.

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
MIN_WINDOWS = 60           # refuse to train on less than about one minute of data
FOLDS = 5                  # contiguous folds for out-of-fold threshold calibration
TARGET_EPISODES = 0        # false alarm episodes allowed on the held-out healthy baseline
MARGIN_WARN_FRAC = 0.5     # warning = high quantile + this fraction of the healthy IQR
MARGIN_ALARM_FRAC = 2.0    # alarm   = high quantile + this fraction of the healthy IQR
MAX_GAP = 2                # samples a missing sensor may be held before the window is invalid
MODEL_FORMAT = 2

# Sensitivity presets. "balanced" finds subtle overloads but can flag an operating point
# far outside the calibrated load range. "conservative" keeps the forest quiet there at
# the cost of missing the weakest faults. See README "Known limits".
SENSITIVITY = {
    "conservative": (1.5, 4.0),
    "balanced": (0.5, 2.0),
    "aggressive": (0.25, 1.5),
}


def _valid(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


class FeatureWindow:
    """Turns the 1 Hz message stream into smoothed feature vectors.

    Features per signal: rolling mean over the last WINDOW samples; for vibration also the
    rolling standard deviation. If a load model is available, the rolling mean of the
    current residual (measured current minus the current expected from the operating point)
    is added. Smoothing makes the score stable, so one noisy reading does not look like a fault.
    """

    def __init__(self, signals, win=WINDOW, load_model=None, max_gap=MAX_GAP):
        self.signals = list(signals)
        self.win = win
        self.load_model = load_model
        self.max_gap = max_gap
        self.buf = {s: deque(maxlen=win) for s in self.signals}
        self.stale = {s: 0 for s in self.signals}
        self.resid = deque(maxlen=win) if self._use_residual() else None
        self.resid_stale = 0
        self.names = self._make_names()

    def _use_residual(self):
        return bool(self.load_model) and "current_a" in self.signals

    def _make_names(self):
        names = []
        for s in self.signals:
            names.append(f"{s}_mean")
            if s == "rms_g":
                names.append("rms_g_std")
        if self._use_residual():
            names.append("current_resid_mean")
        return names

    @property
    def ready(self):
        if any(len(b) < self.win for b in self.buf.values()):
            return False
        return self.resid is None or len(self.resid) >= self.win

    @property
    def missing(self):
        """Signals that have been absent for longer than max_gap samples."""
        return [s for s, n in self.stale.items() if n > self.max_gap]

    def reset(self):
        for b in self.buf.values():
            b.clear()
        for s in self.stale:
            self.stale[s] = 0
        if self.resid is not None:
            self.resid.clear()
        self.resid_stale = 0

    def _residual(self, msg):
        pred = self.predict_current(msg)
        if pred is None or not _valid(msg.get("current_a")):
            return None
        return float(msg["current_a"]) - pred

    def predict_current(self, msg):
        """Current expected from the operating point, or None if a regressor is missing."""
        lm = self.load_model
        if not lm:
            return None
        vals = [msg.get(s) for s in lm["regressors"]]
        if not all(_valid(v) for v in vals):
            return None
        return lm["coef"][0] + sum(c * float(v) for c, v in zip(lm["coef"][1:], vals))

    def update(self, msg):
        """Add one message. Returns a feature list, or None until enough valid history exists."""
        for s in self.signals:
            v = msg.get(s)
            if _valid(v):
                self.buf[s].append(float(v))
                self.stale[s] = 0
            else:
                self.stale[s] += 1
                if self.stale[s] > self.max_gap:
                    self.buf[s].clear()          # sensor gone: invalidate, do not freeze on stale data
                elif self.buf[s]:
                    self.buf[s].append(self.buf[s][-1])   # brief dropout: hold the last value

        if self.resid is not None:
            r = self._residual(msg)
            if r is not None:
                self.resid.append(r)
                self.resid_stale = 0
            else:
                self.resid_stale += 1
                if self.resid_stale > self.max_gap:
                    self.resid.clear()
                elif self.resid:
                    self.resid.append(self.resid[-1])

        if not self.ready:
            return None

        feats = []
        for s in self.signals:
            b = self.buf[s]
            feats.append(sum(b) / len(b))
            if s == "rms_g":
                feats.append(statistics.pstdev(b))
        if self.resid is not None:
            feats.append(sum(self.resid) / len(self.resid))
        return feats


class AnomalyDetector:
    """Loads a trained model and scores live messages. Higher score = more unusual."""

    def __init__(self, bundle):
        self.model = bundle["model"]
        self.signals = bundle["signals"]
        self.win = bundle["win"]
        self.mean = np.array(bundle["mean"], dtype=float)
        self.std = np.array(bundle["std"], dtype=float)
        self.warn = bundle["warn"]
        self.alarm = bundle["alarm"]
        self.load_model = bundle.get("load_model")
        self.format = bundle.get("format", 1)
        self.fw = FeatureWindow(self.signals, self.win, self.load_model)
        self.names = self.fw.names
        expected = bundle.get("features")
        if expected is not None and list(expected) != list(self.names):
            raise ValueError(
                f"Model feature mismatch: file has {list(expected)}, this code builds {self.names}. "
                "Retrain the model with the same iforest.py version."
            )
        if len(self.mean) != len(self.names):
            raise ValueError(
                f"Model has {len(self.mean)} normalisation values but {len(self.names)} features. "
                "Retrain the model."
            )

    @classmethod
    def load(cls, path):
        import joblib
        return cls(joblib.load(path))

    @property
    def required_signals(self):
        return set(self.signals)

    def score(self, msg):
        """Returns (anomaly_score, reason) or None while the feature window is still filling."""
        feats = self.fw.update(msg)
        if feats is None:
            return None
        x = np.asarray([feats], dtype=float)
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
                v = r.get(s)
                try:
                    msg[s] = float(v) if v not in (None, "") else None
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


def _fit_load_model(rows, signals):
    """Fit current_a ~ 1 + operating point, for the load-normalised residual feature.

    Returns None when the fit is weak or there is too little data; the forest then works
    exactly as before (raw rolling means only).
    """
    if "current_a" not in signals:
        return None
    # Vibration, speed and temperature all carry information about the operating point.
    # Speed and temperature are affected by some faults, but over a 5 s window the effect
    # is small compared with the fault itself; the residual still exposes an overload.
    regressors = [s for s in ("rms_g", "rpm", "temp_c") if s in signals]
    if not regressors:
        return None

    X, y = [], []
    for r in rows:
        if r.get("current_a") is None:
            continue
        if not all(_valid(r.get(s)) for s in regressors):
            continue
        X.append([1.0] + [float(r[s]) for s in regressors])
        y.append(float(r["current_a"]))
    if len(X) < 30:
        return None

    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    coef = np.linalg.lstsq(X, y, rcond=None)[0]
    pred = X @ coef
    resid = y - pred
    sigma = float(np.std(resid))
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    if not math.isfinite(sigma) or sigma <= 0:
        return None
    if r2 < 0.25:                       # the operating point does not explain current well enough
        return None
    return {"regressors": regressors, "coef": coef.tolist(),
            "sigma": round(sigma, 6), "r2": round(r2, 4)}


def _features_from_rows(rows, signals, win, load_model):
    fw = FeatureWindow(signals, win, load_model)
    out = []
    for msg in rows:
        f = fw.update(msg)
        if f is not None:
            out.append(f)
    return out


# ------------------------------------------------------------------ calibration
def _make_forest(trees, seed):
    from sklearn.ensemble import IsolationForest
    return IsolationForest(n_estimators=trees, max_samples="auto",
                           random_state=seed, n_jobs=1)


def _oof_score_sequences(feature_blocks, trees, seed, folds=FOLDS):
    """Score every healthy window with a model that never saw it (contiguous K folds).

    Returns a list of score sequences, one per input file, in time order.
    """
    sequences = []
    for feats in feature_blocks:
        n = len(feats)
        if n < folds * 2:
            # Too short for K folds: use a single time-ordered 70/30 split.
            cut = max(1, int(n * 0.7))
            if n - cut < 1:
                continue
            model = _make_forest(trees, seed).fit(np.asarray(feats[:cut]))
            sequences.append([float(-v) for v in model.score_samples(np.asarray(feats[cut:]))])
            continue

        edges = np.linspace(0, n, folds + 1, dtype=int)
        seq = []
        for k in range(folds):
            lo, hi = int(edges[k]), int(edges[k + 1])
            train = feats[:lo] + feats[hi:]
            if len(train) < max(10, MIN_WINDOWS // folds):
                continue
            model = _make_forest(trees, seed).fit(np.asarray(train))
            seq.extend(float(-v) for v in model.score_samples(np.asarray(feats[lo:hi])))
        if seq:
            sequences.append(seq)
    return sequences


def _count_episodes(seq, warn, alarm, n=3, m=5):
    """Replicate monitor.SignalTracker and count NORMAL -> WARNING/ALARM rises."""
    state = 0
    warn_c = alarm_c = ok_c = 0
    episodes = 0
    for v in seq:
        lvl = 2 if v >= alarm else 1 if v >= warn else 0
        warn_c = warn_c + 1 if lvl >= 1 else 0
        alarm_c = alarm_c + 1 if lvl >= 2 else 0
        ok_c = ok_c + 1 if lvl == 0 else 0
        if alarm_c >= n:
            new = 2
        elif warn_c >= n and state < 1:
            new = 1
        elif ok_c >= m:
            new = 0
        else:
            new = state
        if new >= 1 and state < 1:
            episodes += 1
        state = new
    return episodes


def _thresholds_from_sequences(sequences, n=3, m=5,
                               margin_warn=MARGIN_WARN_FRAC,
                               margin_alarm=MARGIN_ALARM_FRAC):
    """Pick warn/alarm from the held-out score distribution and the persistence rule."""
    flat = np.asarray([s for seq in sequences for s in seq], dtype=float)
    if len(flat) < 10:
        raise ValueError("Not enough held-out healthy scores to calibrate thresholds.")

    q_hi = float(np.quantile(flat, 0.995))
    iqr = float(np.quantile(flat, 0.75) - np.quantile(flat, 0.25))
    spread = max(iqr, 1e-6)

    warn = q_hi + margin_warn * spread
    alarm = q_hi + margin_alarm * spread

    # Raise both thresholds until the persistence rule stays quiet on the healthy baseline.
    for _ in range(200):
        episodes = sum(_count_episodes(seq, warn, alarm, n, m) for seq in sequences)
        if episodes <= TARGET_EPISODES:
            break
        warn += 0.25 * spread
        alarm += 0.50 * spread

    if alarm <= warn:
        alarm = warn + spread
    return round(warn, 4), round(alarm, 4), round(spread, 6)


# ------------------------------------------------------------------ training
def train(patterns, out_path, trees=200, win=WINDOW, seed=0, sensitivity="balanced"):
    import joblib
    import sklearn

    if sensitivity not in SENSITIVITY:
        sys.exit(f"Unknown sensitivity '{sensitivity}'. Choose one of {sorted(SENSITIVITY)}.")
    margin_warn, margin_alarm = SENSITIVITY[sensitivity]

    paths = _expand(patterns)
    files = [(p, _read_csv(p)) for p in paths]
    all_rows = [r for _, rows in files for r in rows]
    signals = _choose_signals(all_rows)
    if not signals:
        sys.exit("No usable signals found in the CSV files. Record a baseline with monitor.py first.")

    load_model = _fit_load_model(all_rows, signals)
    feature_blocks = []
    for _, rows in files:
        feats = _features_from_rows(rows, signals, win, load_model)
        if feats:
            feature_blocks.append(feats)

    total = sum(len(b) for b in feature_blocks)
    if total < MIN_WINDOWS:
        sys.exit(f"Only {total} usable windows. Record at least {MIN_WINDOWS} seconds "
                 f"(ideally 5+ minutes) of healthy running.")

    sequences = _oof_score_sequences(feature_blocks, trees, seed)
    if not sequences:
        sys.exit("Could not build held-out scores. Record a longer healthy baseline.")

    try:
        warn, alarm, spread = _thresholds_from_sequences(
            sequences, margin_warn=margin_warn, margin_alarm=margin_alarm)
    except ValueError as exc:
        sys.exit(str(exc))

    X_all = np.asarray([f for b in feature_blocks for f in b], dtype=float)
    final = _make_forest(trees, seed).fit(X_all)

    mean = X_all.mean(axis=0)
    std = np.maximum(X_all.std(axis=0), np.maximum(1e-3 * np.abs(mean), 1e-9))

    fw = FeatureWindow(signals, win, load_model)
    bundle = {
        "format": MODEL_FORMAT,
        "sklearn": sklearn.__version__,
        "model": final,
        "signals": signals,
        "win": win,
        "features": fw.names,
        "mean": mean.tolist(),
        "std": std.tolist(),
        "warn": warn,
        "alarm": alarm,
        "margin_warn": round(margin_warn * spread, 6),
        "margin_alarm": round(margin_alarm * spread, 6),
        "load_model": load_model,
        "calibration": {
            "n_windows": int(total),
            "folds": FOLDS,
            "target_episodes": TARGET_EPISODES,
            "sensitivity": sensitivity,
            "score_iqr": round(spread, 6),
        },
    }
    joblib.dump(bundle, out_path)

    flat = np.asarray([s for seq in sequences for s in seq], dtype=float)
    print(f"Trained on {total} healthy windows from {len(paths)} file(s)")
    print(f"Signals: {signals}")
    print(f"Features: {fw.names}")
    if load_model:
        print(f"Load model: current_a ~ {' + '.join(load_model['regressors'])} "
              f"(R2={load_model['r2']}, sigma={load_model['sigma']} A)")
    else:
        print("Load model: not used (weak fit or missing signals)")
    print(f"Held-out score: median={np.median(flat):.3f}  p99={np.percentile(flat, 99):.3f}  "
          f"max={flat.max():.3f}  ({len(flat)} out-of-fold windows)")
    print(f"Thresholds: warn={warn}  alarm={alarm}  (IQR={spread}, sensitivity={sensitivity})")
    print(f"Saved model to {out_path}")


# ------------------------------------------------------------------ offline evaluation
def evaluate(model_path, patterns, n=3):
    """Replay recorded CSV runs through the detector with the same persistence rule as monitor.py."""
    from monitor import SignalTracker

    for p in _expand(patterns):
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
        a = np.asarray(scores)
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
    t.add_argument("--sensitivity", choices=sorted(SENSITIVITY), default="balanced",
                   help="balanced (default) finds subtle faults; conservative keeps quiet at unseen load")

    e = sub.add_parser("eval", help="replay recorded runs through a trained model")
    e.add_argument("--model", default="model.joblib")
    e.add_argument("--data", nargs="+", required=True)
    e.add_argument("--n", type=int, default=3, help="persistence: consecutive abnormal windows")

    args = ap.parse_args()
    if args.cmd == "train":
        train(args.data, args.out, args.trees, args.win, sensitivity=args.sensitivity)
    else:
        evaluate(args.model, args.data, args.n)


if __name__ == "__main__":
    main()

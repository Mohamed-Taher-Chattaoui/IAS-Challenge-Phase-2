"""Tests for the Isolation Forest implementation. Run from the repository root:

    python -m unittest discover -v

Only the standard library is needed, except for the tests that exercise the forest,
which are skipped when numpy/scikit-learn are not installed.
"""
import contextlib
import csv
import io
import os
import random
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import monitor      # noqa: E402
import simulator    # noqa: E402

try:
    import numpy      # noqa: F401
    import sklearn    # noqa: F401
    import iforest
    HAVE_SKLEARN = True
except ImportError:
    HAVE_SKLEARN = False


@contextlib.contextmanager
def quiet():
    with contextlib.redirect_stdout(io.StringIO()):
        yield


def write_healthy_csv(folder, seconds=300, seed=10):
    """Record a healthy simulated baseline the same way monitor.py --calibrate does."""
    random.seed(seed)
    log = monitor.RunLogger(folder, "baseline")
    mon = monitor.Monitor(monitor.DEFAULT_THRESHOLDS)
    for _, msg in simulator.stream([("healthy", seconds)]):
        state, diag, _, _ = mon.process(msg)
        log.row(msg, state, diag)
    log.close()
    return log.data_path


def synth_rows(n=240, seed=0):
    """Rows where current follows the load, so a load model can be fitted."""
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        load = rng.uniform(0.7, 1.15)
        rows.append({
            "rms_g": 0.05 * (0.8 + 0.2 * load) + rng.gauss(0, 0.002),
            "temp_c": 30.0 + 10.0 * load + rng.gauss(0, 0.1),
            "current_a": 3.0 * load + rng.gauss(0, 0.02),
            "rpm": 1450.0 * (1 - 0.02 * (load - 0.7)) + rng.gauss(0, 3.0),
        })
    return rows


def write_synth_csv(path, n=240, seed=0):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pc_time", "esp_t_ms", "rms_g", "temp_c", "current_a", "rpm"])
        for i, r in enumerate(synth_rows(n, seed)):
            w.writerow(["", i * 1000, r["rms_g"], r["temp_c"], r["current_a"], r["rpm"]])


BASE_MSG = {"rms_g": 0.05, "temp_c": 40.0, "current_a": 2.2, "rpm": 1450.0}


@unittest.skipUnless(HAVE_SKLEARN, "numpy/scikit-learn is not installed")
class TestFeatureWindow(unittest.TestCase):
    def test_window_fills_then_scores(self):
        fw = iforest.FeatureWindow(["rms_g", "temp_c", "current_a", "rpm"], win=5)
        for _ in range(4):
            self.assertIsNone(fw.update(BASE_MSG))
        feats = fw.update(BASE_MSG)
        self.assertIsNotNone(feats)
        self.assertEqual(len(feats), 5)   # rms mean/std + three means
        self.assertEqual(fw.names, ["rms_g_mean", "rms_g_std", "temp_c_mean",
                                    "current_a_mean", "rpm_mean"])

    def test_brief_dropout_is_held_then_invalidates(self):
        fw = iforest.FeatureWindow(["rms_g", "temp_c"], win=3)
        for _ in range(3):
            fw.update(BASE_MSG)
        self.assertIsNotNone(fw.update(dict(BASE_MSG, temp_c=None)))   # gap 1: held
        self.assertIsNotNone(fw.update(dict(BASE_MSG, temp_c=None)))   # gap 2: held
        self.assertIsNone(fw.update(dict(BASE_MSG, temp_c=None)))      # gap 3: invalid
        self.assertIsNone(fw.update(BASE_MSG))                         # refilling
        self.assertIsNone(fw.update(BASE_MSG))
        self.assertIsNotNone(fw.update(BASE_MSG))                      # full again

    def test_residual_feature_reacts_to_overload(self):
        lm = iforest._fit_load_model(synth_rows(), ["rms_g", "temp_c", "current_a", "rpm"])
        self.assertIsNotNone(lm)
        fw = iforest.FeatureWindow(["rms_g", "temp_c", "current_a", "rpm"], win=5, load_model=lm)
        self.assertIn("current_resid_mean", fw.names)

        for _ in range(5):
            fw.update(BASE_MSG)
        normal = fw.update(BASE_MSG)

        over = dict(BASE_MSG, current_a=BASE_MSG["current_a"] * 1.25)
        for _ in range(5):
            fw.update(over)
        loaded = fw.update(over)

        i = fw.names.index("current_resid_mean")
        self.assertGreater(loaded[i], normal[i] + 0.1)


@unittest.skipUnless(HAVE_SKLEARN, "numpy/scikit-learn is not installed")
class TestThresholds(unittest.TestCase):
    def test_ordered_and_quiet_on_healthy(self):
        seq = [0.10 + 0.001 * (i % 3) for i in range(100)]
        warn, alarm, spread = iforest._thresholds_from_sequences([seq])
        self.assertLess(warn, alarm)
        self.assertGreater(spread, 0)
        self.assertEqual(iforest._count_episodes(seq, warn, alarm), 0)

    def test_sustained_spike_detected(self):
        healthy = [0.10] * 100
        warn, alarm, _ = iforest._thresholds_from_sequences([healthy])
        spike = [0.10] * 40 + [0.50] * 5 + [0.10] * 55
        self.assertGreaterEqual(iforest._count_episodes(spike, warn, alarm), 1)

    def test_wider_margins_raise_thresholds(self):
        seq = [0.10 + 0.001 * (i % 3) for i in range(100)]
        warn_b, alarm_b, _ = iforest._thresholds_from_sequences(
            [seq], margin_warn=0.5, margin_alarm=2.0)
        warn_c, alarm_c, _ = iforest._thresholds_from_sequences(
            [seq], margin_warn=1.5, margin_alarm=4.0)
        self.assertGreaterEqual(warn_c, warn_b)
        self.assertGreaterEqual(alarm_c, alarm_b)


@unittest.skipUnless(HAVE_SKLEARN, "numpy/scikit-learn is not installed")
class TestTraining(unittest.TestCase):
    def test_train_load_roundtrip_and_determinism(self):
        import joblib
        with tempfile.TemporaryDirectory() as d:
            csv_path = write_healthy_csv(d)
            m1 = os.path.join(d, "m1.joblib")
            m2 = os.path.join(d, "m2.joblib")
            with quiet():
                iforest.train([csv_path], m1, trees=40, seed=7)
                iforest.train([csv_path], m2, trees=40, seed=7)

            d1 = iforest.AnomalyDetector.load(m1)
            d2 = iforest.AnomalyDetector.load(m2)
            self.assertLess(d1.warn, d1.alarm)
            self.assertEqual((d1.warn, d1.alarm), (d2.warn, d2.alarm))

            for _ in range(8):
                s1 = d1.score(BASE_MSG)
                s2 = d2.score(BASE_MSG)
            self.assertIsNotNone(s1)
            self.assertAlmostEqual(s1[0], s2[0], places=6)

            bundle = joblib.load(m1)
            self.assertEqual(bundle["format"], iforest.MODEL_FORMAT)
            self.assertIn("calibration", bundle)
            self.assertIn("features", bundle)

    def test_training_includes_residual_feature(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "load.csv")
            write_synth_csv(p)
            m = os.path.join(d, "m.joblib")
            with quiet():
                iforest.train([p], m, trees=40, seed=1)
            det = iforest.AnomalyDetector.load(m)
            self.assertIsNotNone(det.load_model)
            self.assertIn("current_resid_mean", det.names)

    def test_missing_signal_invalidates_then_recovers(self):
        with tempfile.TemporaryDirectory() as d:
            csv_path = write_healthy_csv(d)
            m = os.path.join(d, "m.joblib")
            with quiet():
                iforest.train([csv_path], m, trees=40, seed=3)
            det = iforest.AnomalyDetector.load(m)

            for _ in range(5):
                det.score(BASE_MSG)
            self.assertIsNotNone(det.score(BASE_MSG))

            for _ in range(3):
                result = det.score(dict(BASE_MSG, temp_c=None))
            self.assertIsNone(result)

            for _ in range(5):
                result = det.score(BASE_MSG)
            self.assertIsNotNone(result)

    def test_reason_names_the_deviating_signal(self):
        with tempfile.TemporaryDirectory() as d:
            csv_path = write_healthy_csv(d)
            m = os.path.join(d, "m.joblib")
            with quiet():
                iforest.train([csv_path], m, trees=40, seed=5)
            det = iforest.AnomalyDetector.load(m)

            for _ in range(6):
                det.score(BASE_MSG)
            for _ in range(5):
                result = det.score(dict(BASE_MSG, rms_g=5.0))
            self.assertIsNotNone(result)
            self.assertIn("rms_g", result[1])
            self.assertIn("sigma from healthy", result[1])

    def test_tiny_baseline_refused(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "tiny.csv")
            with open(p, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["pc_time", "esp_t_ms", "rms_g", "temp_c", "current_a", "rpm"])
                for i in range(20):
                    w.writerow(["", i * 1000, 0.05, 40.0, 2.2, 1450])
            with self.assertRaises(SystemExit), quiet():
                iforest.train([p], os.path.join(d, "m.joblib"), trees=10)

    def test_unknown_sensitivity_refused(self):
        with self.assertRaises(SystemExit), quiet():
            iforest.train(["unused.csv"], "unused.joblib", sensitivity="turbo")


@unittest.skipUnless(HAVE_SKLEARN, "numpy/scikit-learn is not installed")
class TestModelCompatibility(unittest.TestCase):
    def _old_bundle(self, features=None):
        from sklearn.ensemble import IsolationForest
        import numpy as np
        X = np.random.RandomState(0).normal(size=(80, 5))
        model = IsolationForest(n_estimators=20, random_state=0).fit(X)
        bundle = {
            "model": model,
            "signals": ["rms_g", "temp_c", "current_a", "rpm"],
            "win": 5,
            "mean": X.mean(axis=0).tolist(),
            "std": X.std(axis=0).tolist(),
            "warn": 0.5,
            "alarm": 0.8,
        }
        if features is not None:
            bundle["features"] = features
        return bundle

    def test_old_bundle_without_metadata_loads(self):
        det = iforest.AnomalyDetector(self._old_bundle())
        self.assertIsNone(det.load_model)
        self.assertEqual(len(det.names), 5)

    def test_feature_mismatch_is_rejected(self):
        with self.assertRaises(ValueError):
            iforest.AnomalyDetector(self._old_bundle(features=["only_one"]))


@unittest.skipUnless(HAVE_SKLEARN, "numpy/scikit-learn is not installed")
class TestLoadModel(unittest.TestCase):
    def test_fit_recovers_load_relationship(self):
        lm = iforest._fit_load_model(synth_rows(), ["rms_g", "temp_c", "current_a", "rpm"])
        self.assertIsNotNone(lm)
        self.assertGreater(lm["r2"], 0.5)
        self.assertIn("rms_g", lm["regressors"])
        self.assertGreater(lm["sigma"], 0)

    def test_no_current_signal_means_no_load_model(self):
        rows = [{k: v for k, v in r.items() if k != "current_a"} for r in synth_rows()]
        self.assertIsNone(iforest._fit_load_model(rows, ["rms_g", "temp_c", "rpm"]))


if __name__ == "__main__":
    unittest.main()

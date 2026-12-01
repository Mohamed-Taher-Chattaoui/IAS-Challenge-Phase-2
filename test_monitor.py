"""Tests for SmartPredict. Run from the repository root:

    python -m unittest discover tests -v

Only the standard library is needed, except for the Isolation Forest test,
which is skipped if scikit-learn is not installed.
"""
import json
import os
import random
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import monitor      # noqa: E402
import simulator    # noqa: E402

try:
    import sklearn  # noqa: F401
    import numpy    # noqa: F401
    HAVE_SKLEARN = True
except ImportError:
    HAVE_SKLEARN = False


class TestPersistence(unittest.TestCase):
    def test_state_is_raised_only_after_n_abnormal_readings(self):
        t = monitor.SignalTracker(warn=1.0, alarm=2.0, n=3, m=5)
        self.assertEqual([t.update(1.5), t.update(1.5)], [0, 0])   # two readings: still NORMAL
        self.assertEqual(t.update(1.5), 1)                         # third reading: WARNING

    def test_single_spike_never_alerts(self):
        t = monitor.SignalTracker(warn=1.0, alarm=2.0, n=3, m=5)
        states = [t.update(v) for v in (0.5, 3.0, 0.5, 0.5, 3.0, 0.5)]
        self.assertEqual(max(states), 0)

    def test_alarm_latches_until_m_normal_readings(self):
        t = monitor.SignalTracker(warn=1.0, alarm=2.0, n=3, m=5)
        for _ in range(3):
            t.update(3.0)
        self.assertEqual(t.state, 2)
        for _ in range(4):
            t.update(0.5)
        self.assertEqual(t.state, 2)                               # 4 normal readings: still ALARM
        t.update(0.5)
        self.assertEqual(t.state, 0)                               # 5th: NORMAL

    def test_low_signal_such_as_speed(self):
        t = monitor.SignalTracker(warn=1305, alarm=870, n=3, m=5, low=True)
        for _ in range(3):
            t.update(400)
        self.assertEqual(t.state, 2)


class TestDiagnosis(unittest.TestCase):
    def test_rule_table(self):
        d = monitor.diagnose
        self.assertTrue(d({"current_a": 1, "rpm": 1}).startswith("Jam or stall"))
        self.assertTrue(d({"current_a": 1}).startswith("Overload"))
        self.assertTrue(d({"current_a": 1, "rms_g": 1}).startswith("Overload with abnormal vibration"))
        self.assertTrue(d({"rpm": 2}).startswith("Speed drop"))
        self.assertTrue(d({"rms_g": 1}).startswith("Mechanical fault"))
        self.assertTrue(d({"rms_g": 1, "temp_c": 1}).startswith("Mechanical fault with heating"))
        self.assertTrue(d({"temp_c": 2}).startswith("Overheating"))
        self.assertEqual(d({"rms_g": 0, "temp_c": 0}), "Normal")


class TestIdentityAndMessages(unittest.TestCase):
    def test_identity_comes_from_payload_then_topic_then_defaults(self):
        self.assertEqual(monitor.identify({"chain": "c2", "machine": 7}, "smartpredict/x/y/data", "d", "0"), ("c2", "7"))
        self.assertEqual(monitor.identify({}, "smartpredict/chain1/3/data", "d", "0"), ("chain1", "3"))
        self.assertEqual(monitor.identify({}, "smartpredict/motor1/data", "chain1", "1"), ("chain1", "1"))

    def test_bad_values_are_dropped_but_the_rest_is_kept(self):
        msg = monitor.parse_message(b'{"rms_g": NaN, "rpm": 1450, "temp_c": true, "extra": 1}')
        self.assertEqual(msg, {"rpm": 1450, "extra": 1})
        self.assertIsNone(monitor.parse_message(b"not json"))
        self.assertIsNone(monitor.parse_message(b"[1, 2]"))

    def test_per_machine_file_names(self):
        self.assertEqual(monitor.per_machine_path("thresholds.json", "chain1_7"), "thresholds_chain1_7.json")
        self.assertEqual(monitor.per_machine_path("model.joblib", "chain1_7"), "model_chain1_7.joblib")


class TestAlert(unittest.TestCase):
    def test_alert_names_chain_machine_cause_and_readings(self):
        msg = {"rms_g": 0.0517, "temp_c": 37.98, "current_a": 4.96, "rpm": 787}
        alert = monitor.build_alert("chain1", "7", 2, "Jam or stall (high current, low speed)", msg, 0.7)
        self.assertEqual((alert["chain"], alert["machine"], alert["state"]), ("chain1", "7", "ALARM"))
        self.assertEqual(alert["readings"], msg)
        text = monitor.alert_text(alert)
        for expected in ("MAINTENANCE ALERT [ALARM]", "Production chain: chain1", "Machine no.: 7",
                         "Cause: Jam or stall", "vibration 0.0517 g", "current 4.96 A", "speed 787 rpm"):
            self.assertIn(expected, text)
        json.dumps(alert)                                          # must be JSON-serializable


def run_scenario(monitor_obj, scenario=None, seed=1):
    random.seed(seed)
    events = []
    for phase, msg in simulator.stream(scenario):
        state, diagnosis, _, changed = monitor_obj.process(msg)
        if changed:
            events.append((msg["t"] // 1000, monitor.STATE_NAMES[state], diagnosis))
    return events


class TestRulesOnScenario(unittest.TestCase):
    def test_healthy_machine_raises_no_alert(self):
        mon = monitor.Monitor(monitor.DEFAULT_THRESHOLDS, 3, 5)
        self.assertEqual(run_scenario(mon, [("healthy", 300)]), [])

    def test_fault_scenario_is_detected_and_diagnosed(self):
        mon = monitor.Monitor(monitor.DEFAULT_THRESHOLDS, 3, 5)
        events = run_scenario(mon)
        causes = " | ".join(d for _, _, d in events)
        self.assertIn("Mechanical fault", causes)       # imbalance
        self.assertIn("Jam or stall", causes)           # jam
        self.assertIn("Overheating", causes)            # overheating
        self.assertTrue(all(t >= 30 for t, _, _ in events), "no alert during the first healthy 30 s")


@unittest.skipUnless(HAVE_SKLEARN, "scikit-learn is not installed")
class TestIsolationForest(unittest.TestCase):
    def test_train_score_and_combined_monitoring(self):
        import iforest
        with tempfile.TemporaryDirectory() as d:
            random.seed(10)
            log = monitor.RunLogger(d, "baseline")
            base_mon = monitor.Monitor(monitor.DEFAULT_THRESHOLDS)
            for _, msg in simulator.stream([("healthy", 300)]):
                state, diag, _, _ = base_mon.process(msg)
                log.row(msg, state, diag)
            log.close()
            model_path = os.path.join(d, "model.joblib")
            iforest.train([log.data_path], model_path)
            det = iforest.AnomalyDetector.load(model_path)
            self.assertLess(det.warn, det.alarm)
            self.assertEqual(det.signals, ["rms_g", "temp_c", "current_a", "rpm"])

            mon = monitor.Monitor(monitor.DEFAULT_THRESHOLDS, 3, 5, det)
            events = run_scenario(mon, seed=11)
            self.assertTrue(any("Jam or stall" in dgn for _, _, dgn in events))
            self.assertTrue(all(t >= 30 for t, _, _ in events), "no false alert on unseen healthy data")
            self.assertIsNotNone(mon.last_score)


if __name__ == "__main__":
    unittest.main()

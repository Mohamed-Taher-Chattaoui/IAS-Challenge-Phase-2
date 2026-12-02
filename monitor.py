#!/usr/bin/env python3
"""
SmartPredict - central monitor (software side).

Runs on the central computer. It listens to EVERY machine in EVERY production chain,
runs the detection per machine, and when a machine changes state it issues a
MAINTENANCE ALERT that says:  production chain, machine number, cause and readings.

    MAINTENANCE ALERT [ALARM]
    Production chain: chain1
    Machine no.: 7
    Cause: Jam or stall (high current, low speed)
    Readings: vibration 0.312 g | temperature 61.2 C | current 6.4 A | speed 410 rpm
    Time: 2026-11-29T14:03:12

Where the alert goes (all at once)
    1. the screen of this computer
    2. runs/alerts.jsonl           one JSON line per alert (central log)
    3. MQTT topic  smartpredict/alerts/<chain>/<machine>   for any other central system
    4. --central-url URL           optional: the alert as JSON by HTTP POST
    5. Telegram                    optional: set TG_TOKEN and TG_CHAT_ID

Detection: COMBINED (rules + Isolation Forest) - the default
    Rules: per-signal thresholds with a persistence rule (N abnormal readings to raise,
    M normal ones to clear) and a rule table that names the likely cause.
    Isolation Forest (iforest.py): learned from that machine's healthy baseline.
    The overall state is the worst of the two. Without a trained model the monitor
    falls back to rules only and says so.

Each machine is identified by the "chain" and "machine" fields of its message (or by its
topic smartpredict/<chain>/<machine>/data) and has its own thresholds and model:
thresholds_<chain>_<machine>.json and model_<chain>_<machine>.joblib.

Install:
    pip install paho-mqtt scikit-learn numpy      (and a broker: Mosquitto, port 1883)

Typical use:
    1. For each machine, with that machine running healthy at its normal loads:
         python monitor.py --calibrate 300 --chain chain1 --machine 7
    2. Then, for the whole plant:
         python monitor.py
    Optional: --rules-only   ignore the forest      --central-url http://host/alerts
    While running, type  m  + Enter  when you introduce a fault (all machines), or
    m 7  for machine 7 only. The time is stored in the events file.
"""
import argparse
import csv
import json
import math
import os
import statistics
import sys
import threading
import time
import urllib.parse
import urllib.request
from datetime import datetime

STATE_NAMES = ["NORMAL", "WARNING", "ALARM"]

# Placeholder thresholds. Replace them with values from --calibrate or from your baseline data.
DEFAULT_THRESHOLDS = {
    "rms_g": {"warn": 0.10, "alarm": 0.25},
    "temp_c": {"warn": 60.0, "alarm": 75.0},
    "current_a": {"warn": 4.0, "alarm": 5.5},
    "rpm_nominal": 1450.0,
    "rpm_warn_frac": 0.90,    # speed below 90 % of nominal = warning
    "rpm_alarm_frac": 0.60,   # speed below 60 % of nominal = alarm
}

# How --calibrate turns a healthy baseline into thresholds:
#   warn  = mean + max(4 * std, margin_warn)      alarm = mean + max(8 * std, margin_alarm)
CAL_RULES = {
    "rms_g": ("rel", 0.5, 1.0),        # margins as a fraction of the mean
    "current_a": ("rel", 0.2, 0.4),
    "temp_c": ("abs", 10.0, 20.0),     # margins in degrees C
}


class SignalTracker:
    """One signal -> one state (0 NORMAL, 1 WARNING, 2 ALARM) with persistence."""

    def __init__(self, warn, alarm, n, m, low=False):
        self.warn, self.alarm, self.n, self.m, self.low = warn, alarm, n, m, low
        self.state = 0
        self.warn_count = 0
        self.alarm_count = 0
        self.ok_count = 0

    def level(self, v):
        if self.low:
            return 2 if v <= self.alarm else 1 if v <= self.warn else 0
        return 2 if v >= self.alarm else 1 if v >= self.warn else 0

    def update(self, v):
        lvl = self.level(v)
        self.warn_count = self.warn_count + 1 if lvl >= 1 else 0
        self.alarm_count = self.alarm_count + 1 if lvl >= 2 else 0
        self.ok_count = self.ok_count + 1 if lvl == 0 else 0

        if self.alarm_count >= self.n:
            self.state = 2
        elif self.warn_count >= self.n and self.state < 1:
            self.state = 1
        elif self.ok_count >= self.m:
            self.state = 0
        return self.state


def diagnose(states):
    """Rule table: combine per-signal states into one diagnosis."""
    vib = states.get("rms_g", 0) >= 1
    temp = states.get("temp_c", 0) >= 1
    cur = states.get("current_a", 0) >= 1
    spd = states.get("rpm", 0) >= 1

    if cur and spd:
        return "Jam or stall (high current, low speed)"
    if cur and vib:
        return "Overload with abnormal vibration"
    if cur:
        return "Overload (high current)"
    if spd:
        return "Speed drop (belt slip or supply problem)"
    if vib and temp:
        return "Mechanical fault with heating (bearing?)"
    if vib:
        return "Mechanical fault (imbalance, looseness, bearing wear)"
    if temp:
        return "Overheating (cooling or ventilation problem)"
    return "Normal"


class Monitor:
    def __init__(self, thresholds, n=3, m=5, detector=None):
        th = thresholds
        self.trackers = {
            "rms_g": SignalTracker(th["rms_g"]["warn"], th["rms_g"]["alarm"], n, m),
            "temp_c": SignalTracker(th["temp_c"]["warn"], th["temp_c"]["alarm"], n, m),
            "current_a": SignalTracker(th["current_a"]["warn"], th["current_a"]["alarm"], n, m),
            "rpm": SignalTracker(th["rpm_nominal"] * th["rpm_warn_frac"],
                                 th["rpm_nominal"] * th["rpm_alarm_frac"], n, m, low=True),
        }
        self.detector = detector            # optional Isolation Forest (iforest.AnomalyDetector)
        if detector is not None:
            # The anomaly score goes through the same persistence rule as every other signal.
            # Its features are already averaged over detector.win seconds, which acts as hysteresis,
            # so it needs that much less "consecutive normal samples" to clear (otherwise it would
            # keep alarming for several seconds after the rules have already returned to NORMAL).
            m_anomaly = max(1, m - (detector.win - 1))
            self.trackers["anomaly"] = SignalTracker(detector.warn, detector.alarm, n, m_anomaly)
        self.last_score = None
        self.anomaly_reason = ""
        self.overall = 0
        self.diagnosis = "Normal"

    def process(self, msg):
        """Feed one message (dict). Returns (overall_state, diagnosis, states, changed)."""
        states = {}
        for name, tracker in self.trackers.items():
            v = msg.get(name)
            if isinstance(v, (int, float)):
                states[name] = tracker.update(float(v))

        self.last_score = None
        if self.detector is not None:
            res = self.detector.score(msg)
            if res is not None:
                self.last_score, reason = res
                trk = self.trackers["anomaly"]
                if trk.state == 0 and self.last_score >= trk.warn:
                    self.anomaly_reason = reason     # frozen once the anomaly state is raised
                states["anomaly"] = trk.update(self.last_score)
            elif self.trackers["anomaly"].state:
                # a field dropped out for a moment: hold the current anomaly state, do not drop it
                states["anomaly"] = self.trackers["anomaly"].state

        overall = max(states.values()) if states else 0
        diagnosis = diagnose(states)
        if diagnosis == "Normal" and states.get("anomaly", 0) >= 1:
            diagnosis = f"Unusual pattern (Isolation Forest): {self.anomaly_reason}"
        changed = (overall != self.overall) or (diagnosis != self.diagnosis)
        self.overall, self.diagnosis = overall, diagnosis
        return overall, diagnosis, states, changed


class RunLogger:
    FIELDS = ["pc_time", "esp_t_ms", "rms_g", "temp_c", "current_a", "rpm",
              "anomaly_score", "state", "diagnosis"]

    def __init__(self, folder, label):
        os.makedirs(folder, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.label = label
        self.data_path = os.path.join(folder, f"{label}_{stamp}.csv")
        self.event_path = os.path.join(folder, f"{label}_{stamp}_events.csv")
        self.data_file = open(self.data_path, "w", newline="")
        self.event_file = open(self.event_path, "w", newline="")
        self.data = csv.writer(self.data_file)
        self.events = csv.writer(self.event_file)
        self.data.writerow(self.FIELDS)
        self.events.writerow(["pc_time", "label", "event", "detail"])
        self.lock = threading.Lock()

    def row(self, msg, state, diagnosis, score=None):
        with self.lock:
            self.data.writerow([
                datetime.now().isoformat(timespec="milliseconds"), msg.get("t", ""),
                msg.get("rms_g", ""), msg.get("temp_c", ""), msg.get("current_a", ""),
                msg.get("rpm", ""), "" if score is None else round(score, 4),
                STATE_NAMES[state], diagnosis])
            self.data_file.flush()

    def close(self):
        with self.lock:
            self.data_file.close()
            self.event_file.close()

    def event(self, event, detail=""):
        with self.lock:
            self.events.writerow([datetime.now().isoformat(timespec="milliseconds"),
                                  self.label, event, detail])
            self.event_file.flush()


def parse_message(payload):
    """Decode one MQTT payload. Returns a dict of the known numeric fields, or None if unusable."""
    try:
        msg = json.loads(payload)
    except ValueError:
        return None
    if not isinstance(msg, dict):
        return None
    for key in ("rms_g", "temp_c", "current_a", "rpm"):
        v = msg.get(key)
        if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)):
            msg.pop(key)            # drop a bad value but keep the rest of the message
    return msg


def send_telegram(text):
    token, chat = os.environ.get("TG_TOKEN"), os.environ.get("TG_CHAT_ID")
    if not token or not chat:
        return
    try:
        url = f"https://api.telegram.org/bot{token}/sendMessage"
        data = urllib.parse.urlencode({"chat_id": chat, "text": text}).encode()
        urllib.request.urlopen(urllib.request.Request(url, data=data), timeout=5)
    except Exception as exc:  # never let a notification failure stop monitoring
        print(f"  (Telegram failed: {exc})")


def calibrate(samples, rpm_samples, path):
    th = json.loads(json.dumps(DEFAULT_THRESHOLDS))
    for sig, (kind, mw, ma) in CAL_RULES.items():
        vals = samples.get(sig, [])
        if len(vals) < 10:
            print(f"  {sig}: not enough data, keeping defaults")
            continue
        mean, std = statistics.mean(vals), statistics.pstdev(vals)
        margin_w = mw * mean if kind == "rel" else mw
        margin_a = ma * mean if kind == "rel" else ma
        th[sig] = {"warn": round(mean + max(4 * std, margin_w), 4),
                   "alarm": round(mean + max(8 * std, margin_a), 4)}
        print(f"  {sig}: mean={mean:.4f} std={std:.4f} -> warn={th[sig]['warn']} alarm={th[sig]['alarm']}")
    if len(rpm_samples) >= 10:
        th["rpm_nominal"] = round(statistics.mean(rpm_samples), 1)
        print(f"  rpm: nominal={th['rpm_nominal']}")
    with open(path, "w") as f:
        json.dump(th, f, indent=2)
    print(f"Saved thresholds to {path}")


ALERT_TOPIC = "smartpredict/alerts"
DEFAULT_TOPIC = "smartpredict/+/+/data"
READING_LABELS = (("rms_g", "vibration", "g"), ("temp_c", "temperature", "C"),
                  ("current_a", "current", "A"), ("rpm", "speed", "rpm"))


def train_forest(csv_path, model_path, sensitivity="balanced"):
    """Train the Isolation Forest from a recorded healthy baseline. Never raises."""
    try:
        import iforest
        iforest.train([csv_path], model_path, sensitivity=sensitivity)
        return True
    except ImportError as exc:
        print(f"Isolation Forest skipped ({exc}). Install it with: pip install scikit-learn numpy")
    except SystemExit as exc:                 # iforest exits with a message when there is too little data
        print(f"Isolation Forest skipped: {exc}")
    return False


def per_machine_path(path, tag):
    base, ext = os.path.splitext(path)
    return f"{base}_{tag}{ext}"


def first_existing(*paths):
    return next((p for p in paths if os.path.exists(p)), None)


def load_detector(model_path, rules_only, hint):
    """Returns (detector or None, banner text). Combined is the default."""
    if rules_only:
        return None, "Mode: RULES ONLY (forced by --rules-only)"
    if model_path is None:
        return None, f"WARNING: no Isolation Forest model found. Mode: RULES ONLY. {hint}"
    try:
        from iforest import AnomalyDetector
        det = AnomalyDetector.load(model_path)
    except Exception as exc:                  # scikit-learn missing, damaged or incompatible file, ...
        return None, f"WARNING: could not load {model_path} ({exc}). Mode: RULES ONLY."
    return det, (f"Mode: COMBINED (rules + Isolation Forest), model {model_path}, "
                 f"signals={det.signals}, warn={det.warn}, alarm={det.alarm}")


# ------------------------------------------------------------------ identity and alerts
def identify(msg, topic, default_chain, default_machine):
    """Which machine sent this? Payload first, then the topic, then the defaults."""
    chain, machine = msg.get("chain"), msg.get("machine")
    parts = (topic or "").split("/")
    if len(parts) == 4:
        chain = parts[1] if chain is None else chain
        machine = parts[2] if machine is None else machine
    return (str(chain if chain is not None else default_chain),
            str(machine if machine is not None else default_machine))


def readings_text(readings):
    return " | ".join(f"{label} {readings[key]} {unit}"
                      for key, label, unit in READING_LABELS if key in readings)


def build_alert(chain, machine, state, diagnosis, msg, score):
    return {
        "time": datetime.now().isoformat(timespec="seconds"),
        "chain": chain,
        "machine": machine,
        "state": STATE_NAMES[state],
        "diagnosis": diagnosis,
        "readings": {k: msg[k] for k, _, _ in READING_LABELS if isinstance(msg.get(k), (int, float))},
        "anomaly_score": None if score is None else round(score, 4),
    }


def alert_text(a):
    title = "MAINTENANCE ALERT" if a["state"] != "NORMAL" else "MAINTENANCE ALERT CLEARED"
    return (f"{title} [{a['state']}]\nProduction chain: {a['chain']}\nMachine no.: {a['machine']}\n"
            f"Cause: {a['diagnosis']}\nReadings: {readings_text(a['readings'])}\nTime: {a['time']}")


def post_json(url, payload):
    try:
        req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=5)
    except Exception as exc:                  # a down central system must never stop the monitoring
        print(f"  (central computer did not accept the alert: {exc})")


def deliver_alert(client, alert, args):
    text = alert_text(alert)
    print("\n" + "=" * 64 + "\n" + text + "\n" + "=" * 64 + "\n")
    with open(os.path.join(args.out, "alerts.jsonl"), "a") as f:
        f.write(json.dumps(alert) + "\n")
    try:
        client.publish(f"{ALERT_TOPIC}/{alert['chain']}/{alert['machine']}", json.dumps(alert), qos=1)
    except Exception as exc:
        print(f"  (could not publish the alert on MQTT: {exc})")
    if args.central_url:
        threading.Thread(target=post_json, args=(args.central_url, alert), daemon=True).start()
    threading.Thread(target=send_telegram, args=(text,), daemon=True).start()


class MachineRuntime:
    """Everything one machine needs: its thresholds, its forest, its logger."""

    def __init__(self, chain, machine, args):
        self.chain, self.machine = chain, machine
        tag = f"{chain}_{machine}"
        thr_file = first_existing(per_machine_path(args.thresholds, tag), args.thresholds)
        if thr_file:
            with open(thr_file) as f:
                thresholds = {**DEFAULT_THRESHOLDS, **json.load(f)}
            note = f"thresholds from {thr_file}"
        else:
            thresholds = DEFAULT_THRESHOLDS
            note = "WARNING: placeholder thresholds, calibrate this machine first"
        hint = f"Run: python monitor.py --calibrate 300 --chain {chain} --machine {machine}"
        self.detector, banner = load_detector(
            first_existing(per_machine_path(args.model, tag), args.model), args.rules_only, hint)
        self.mon = Monitor(thresholds, args.n, args.m, self.detector)
        self.log = RunLogger(args.out, f"{args.label}_{tag}")
        self.seen = {"n": 0, "scored": False, "warned": False}
        print(f"\n[new machine] chain {chain}, machine {machine}: {note}\n              {banner}\n"
              f"              logging to {self.log.data_path}")


def main():
    import paho.mqtt.client as mqtt

    ap = argparse.ArgumentParser(description="SmartPredict central monitor")
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=1883)
    ap.add_argument("--topic", default=None, help=f"default: {DEFAULT_TOPIC} (all machines)")
    ap.add_argument("--chain", default=None, help="production chain (for --calibrate, or as default name)")
    ap.add_argument("--machine", default=None, help="machine number (for --calibrate, or as default)")
    ap.add_argument("--label", default="run", help="run1, imbalance, loose_mount, heat, ...")
    ap.add_argument("--out", default="runs", help="folder for CSV files and alerts.jsonl")
    ap.add_argument("--thresholds", default="thresholds.json", help="rule thresholds file")
    ap.add_argument("--model", default="model.joblib", help="Isolation Forest model file")
    ap.add_argument("--sensitivity", choices=["conservative", "balanced", "aggressive"],
                    default="balanced",
                    help="forest sensitivity (default balanced; conservative keeps quiet at unseen load)")
    ap.add_argument("--rules-only", action="store_true", help="do not use the Isolation Forest")
    ap.add_argument("--central-url", default=None, help="also POST every alert as JSON to this URL")
    ap.add_argument("--n", type=int, default=3, help="consecutive abnormal samples to raise a state")
    ap.add_argument("--m", type=int, default=5, help="consecutive normal samples to clear a state")
    ap.add_argument("--calibrate", type=int, metavar="SECONDS",
                    help="record a healthy baseline for this long, then build the thresholds and the model")
    args = ap.parse_args()
    default_chain, default_machine = args.chain or "chain1", args.machine or "1"

    try:
        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    except AttributeError:
        client = mqtt.Client()

    # ---------------- calibration mode: builds BOTH the rule thresholds and the forest ----------------
    if args.calibrate:
        target = (str(args.chain), str(args.machine)) if args.chain and args.machine else None
        tag = f"{target[0]}_{target[1]}" if target else None
        thr_path = per_machine_path(args.thresholds, tag) if tag else args.thresholds
        model_path = per_machine_path(args.model, tag) if tag else args.model
        sub_topic = (f"smartpredict/{target[0]}/{target[1]}/data" if target
                     else (args.topic or DEFAULT_TOPIC))
        samples = {k: [] for k in CAL_RULES}
        rpm_samples = []
        baseline_log = RunLogger(args.out, f"calibration_{tag}" if tag else "calibration")
        start = time.time()

        def on_connect(c, userdata, flags, rc, *extra):
            c.subscribe(sub_topic)

        def on_message(c, userdata, message):
            msg = parse_message(message.payload)
            if msg is None:
                return
            if target and identify(msg, message.topic, default_chain, default_machine) != target:
                return                              # another machine: not part of this baseline
            for k in samples:
                if isinstance(msg.get(k), (int, float)):
                    samples[k].append(float(msg[k]))
            if isinstance(msg.get("rpm"), (int, float)):
                rpm_samples.append(float(msg["rpm"]))
            baseline_log.row(msg, 0, "Normal")

        if args.calibrate < 120:
            print("Tip: use at least 300 s, and let the machine run at the loads it really sees, "
                  "otherwise normal operation may look abnormal.")
        client.on_connect, client.on_message = on_connect, on_message
        client.connect_async(args.host, args.port)     # keeps retrying if the broker is not up yet
        client.loop_start()
        who = f"chain {target[0]}, machine {target[1]}" if target else "the machine on this topic"
        print(f"Calibrating {who} for {args.calibrate} s. Keep it running healthy...")
        while time.time() - start < args.calibrate:
            time.sleep(1)
        client.loop_stop()
        if not any(samples.values()):
            print("No data received. Check that the ESP32 (or simulator.py) is publishing to the same "
                  "broker, and that the chain and machine number match.")
            return
        print("\nRule thresholds:")
        calibrate(samples, rpm_samples, thr_path)
        print("\nIsolation Forest:")
        ok = train_forest(baseline_log.data_path, model_path, args.sensitivity)
        print("\nReady: " + ("run  python monitor.py  for COMBINED monitoring." if ok else
                              "rules-only monitoring (the forest could not be built)."))
        return

    # ---------------- monitoring mode: all machines ----------------
    topic = args.topic or DEFAULT_TOPIC
    machines = {}
    print(f"Central monitor. Listening on {topic}")
    print(f"Alerts go to: screen, {os.path.join(args.out, 'alerts.jsonl')}, MQTT {ALERT_TOPIC}/<chain>/<machine>"
          + (f", {args.central_url}" if args.central_url else "") + "\n")
    print("Type  m + Enter  when you introduce a fault (m 7 for machine 7 only).\n")

    def on_connect(c, userdata, flags, rc, *extra):
        c.subscribe(topic)
        print(f"Connected, listening on {topic}")

    def on_message(c, userdata, message):
        msg = parse_message(message.payload)
        if msg is None:
            return
        chain, machine = identify(msg, message.topic, default_chain, default_machine)
        rt = machines.get((chain, machine))
        if rt is None:
            rt = machines[(chain, machine)] = MachineRuntime(chain, machine, args)
        state, diagnosis, states, changed = rt.mon.process(msg)
        rt.log.row(msg, state, diagnosis, rt.mon.last_score)

        # the forest silently does nothing if the live data lacks a signal it was trained on: say so
        seen = rt.seen
        seen["n"] += 1
        seen["scored"] = seen["scored"] or rt.mon.last_score is not None
        if rt.detector is not None and not seen["warned"] and seen["n"] >= 30 and not seen["scored"]:
            seen["warned"] = True
            print(f"WARNING [{chain}/{machine}]: the Isolation Forest is not scoring. It was trained with "
                  f"{rt.detector.signals}; the live data must contain all of them. Rules only until it does.")

        score_txt = "" if rt.mon.last_score is None else f" score={rt.mon.last_score:.3f}"
        print(f"{datetime.now():%H:%M:%S} [{chain}/{machine}] {STATE_NAMES[state]:8s} "
              f"vib={msg.get('rms_g')} temp={msg.get('temp_c')} cur={msg.get('current_a')} "
              f"rpm={msg.get('rpm')}{score_txt}  {diagnosis}")
        if changed:
            alert = build_alert(chain, machine, state, diagnosis, msg, rt.mon.last_score)
            rt.log.event("STATE_CHANGE", json.dumps(alert))
            deliver_alert(c, alert, args)

    def marker_thread():
        for text in sys.stdin:
            parts = text.split()
            if parts and parts[0].lower() == "m":
                for (chain, machine), rt in list(machines.items()):
                    if len(parts) == 1 or parts[1] == machine:
                        rt.log.event("MARK", "fault introduced")
                        print(f">>> fault marker saved for chain {chain}, machine {machine}")

    client.on_connect, client.on_message = on_connect, on_message
    threading.Thread(target=marker_thread, daemon=True).start()
    client.connect_async(args.host, args.port)
    try:
        client.loop_forever(retry_first_connection=True)
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()

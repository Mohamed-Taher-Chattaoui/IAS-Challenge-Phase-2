#!/usr/bin/env python3
"""
SmartPredict - fake motor data publisher.

Publishes the same JSON the ESP32 sends, so the software side can be built
and tested before the hardware works:

    {"t": 123456, "rms_g": 0.052, "temp_c": 41.3, "current_a": 2.4, "rpm": 1450}

Scenario (one loop iteration = one simulated second):
    healthy -> imbalance (vibration rises) -> healthy -> jam (current up, rpm down)
    -> healthy -> overheating (temperature rises) -> healthy

Usage:
    pip install paho-mqtt
    python simulator.py                       # broker on localhost, real time
    python simulator.py --chain chain1 --machine 7   # simulate machine no. 7 of chain1
    python simulator.py --host 192.168.1.50 --speedup 5
    python simulator.py --baseline 300 --speedup 10   # 5 minutes of healthy data only
"""
import argparse
import json
import random
import time

# (name, duration in seconds)
SCENARIO = [
    ("healthy", 30),
    ("imbalance", 30),
    ("healthy", 15),
    ("jam", 20),
    ("healthy", 15),
    ("overheat", 40),
    ("healthy", 20),
]

BASE = {"rms_g": 0.040, "temp_c": 38.0, "current_a": 2.2, "rpm": 1450.0}


def sample(phase, k, duration, temp_state):
    """Return one measurement dict for second k of the given phase."""
    frac = min(1.0, k / max(1, duration - 1))
    rms = random.gauss(BASE["rms_g"], 0.004)
    cur = random.gauss(BASE["current_a"], 0.05)
    rpm = random.gauss(BASE["rpm"], 5)
    target_temp = BASE["temp_c"]

    if phase == "imbalance":
        rms += 0.30 * frac
    elif phase == "jam":
        cur += 4.3 * min(1.0, frac * 3)
        rpm -= 1050 * min(1.0, frac * 3)
        rms += 0.05 * frac
    elif phase == "overheat":
        target_temp = BASE["temp_c"] + 48 * frac

    # temperature moves slowly toward its target
    temp_state += (target_temp - temp_state) * 0.15
    temp = temp_state + random.gauss(0, 0.1)

    return (
        {"rms_g": round(max(rms, 0), 4), "temp_c": round(temp, 2),
         "current_a": round(max(cur, 0), 2), "rpm": round(max(rpm, 0))},
        temp_state,
    )


def stream(scenario=None):
    """Generator yielding (phase, message_dict): one pass of the scenario."""
    temp_state = BASE["temp_c"]
    t = 0
    for phase, duration in (scenario or SCENARIO):
        for k in range(duration):
            msg, temp_state = sample(phase, k, duration, temp_state)
            msg["t"] = t * 1000
            t += 1
            yield phase, msg


def main():
    import paho.mqtt.client as mqtt

    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=1883)
    ap.add_argument("--chain", default="chain1", help="production chain name")
    ap.add_argument("--machine", type=int, default=1, help="machine number inside the chain")
    ap.add_argument("--topic", default=None, help="default: smartpredict/<chain>/<machine>/data")
    ap.add_argument("--speedup", type=float, default=1.0, help="2 = twice as fast")
    ap.add_argument("--loop", action="store_true", help="repeat the scenario forever")
    ap.add_argument("--baseline", type=int, metavar="SECONDS",
                    help="healthy data only, for this many seconds (to record a training baseline)")
    args = ap.parse_args()

    try:
        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)  # paho-mqtt >= 2.0
    except AttributeError:
        client = mqtt.Client()                                  # paho-mqtt 1.x
    topic = args.topic or f"smartpredict/{args.chain}/{args.machine}/data"
    client.connect(args.host, args.port)
    client.loop_start()

    while True:
        scenario = [("healthy", args.baseline)] if args.baseline else None
        for phase, msg in stream(scenario):
            msg = {"chain": args.chain, "machine": args.machine, **msg}
            client.publish(topic, json.dumps(msg))
            print(f"[{phase:9s}] {msg}")
            time.sleep(1.0 / args.speedup)
        if not args.loop:
            break

    client.loop_stop()
    client.disconnect()


if __name__ == "__main__":
    main()

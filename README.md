# SmartPredict

**Early warning for machines in a production chain.** SmartPredict watches a machine, and when something goes wrong it issues one clear maintenance alert on a central computer: **which production chain, which machine number, what readings, and the likely cause.**

Team FutureMotion · IAS Challenge, TSYP14 (IEEE IAS Tunisia Section Chapter) · Phase 2

```
MAINTENANCE ALERT [ALARM]
Production chain: chain1
Machine no.: 7
Cause: Jam or stall (high current, low speed)
Readings: vibration 0.0517 g | temperature 37.98 C | current 4.96 A | speed 787 rpm
Time: 2026-11-29T14:03:12
```

## The problem

In a production chain, one stopped machine halts everything downstream. In the plant studied in Phase 1, availability was 88%, which is 86.4 hours of downtime in a 720-hour month, and faults were usually found only after the machine had failed. SmartPredict replaces periodic manual inspection with continuous measurement and an alert that tells maintenance where to go and what to look at.

## How it works

```
+---------+     +--------------+     +-------------+     +------------------+     +-------------------+
| Machine | --> | ESP32        | --> | MQTT broker | --> | Central monitor  | --> | Maintenance alert |
| sensors |     | edge node    |     | (Wi-Fi)     |     | rules + forest   |     | chain, machine,   |
|         |     | 1 kHz, JSON  |     | Mosquitto   |     | one state per    |     | cause, readings   |
+---------+     +--------------+     +-------------+     | machine          |     +-------------------+
                                                         +------------------+
```

1. **Measure.** An ESP32 on each machine samples vibration, temperature, motor current and speed, and sends one small JSON message per second that carries its production-chain name and machine number.
2. **Detect.** The central monitor evaluates each machine separately with threshold rules plus a persistence rule (3 abnormal readings raise a state, 5 normal readings clear it), and with an Isolation Forest trained on that machine's healthy baseline.
3. **Alert.** On every change of state the monitor issues the maintenance alert: on screen, in `runs/alerts.jsonl`, on the MQTT topic `smartpredict/alerts/<chain>/<machine>`, and optionally by HTTP POST (`--central-url`) or Telegram.

Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Repository

| Path | Purpose |
|---|---|
| `monitor.py` | Central monitor: calibration, per-machine detection, logging, maintenance alerts |
| `iforest.py` | Isolation Forest: training, scoring, offline evaluation |
| `simulator.py` | Simulated machines that publish like a real node (test without hardware) |
| `benchmark.py` | Seeded validation on 100 simulated conditions plus a stress test |
| `benchmark_results.csv` | Per-run results of that benchmark |
| `smartpredict_esp32/` | Arduino firmware of the edge node (C++, FreeRTOS tasks) |
| `tests/` | Unit and end-to-end tests (standard-library runner) |
| `docs/` | Architecture, user manual, bench test protocol |
| `examples/` | Example thresholds file and example alert |
| `dist/smartpredict-github.zip` | Packaged snapshot of the project for submission |
| `requirements.txt` | Python dependencies |
| `LICENSE` | MIT license |

## Quick start

**Requirements:** Python 3.9 or newer (tested on 3.12), an MQTT broker ([Mosquitto](https://mosquitto.org)), and for real hardware the Arduino IDE with the ESP32 board package.

```bash
pip install -r requirements.txt
```

### Try it without hardware

Start Mosquitto, then use two more terminals.

**1. Calibrate on simulated healthy data**

```bash
# terminal A: listen to machine 7 and build its thresholds and model
python monitor.py --calibrate 60 --chain chain1 --machine 7

# terminal B: while A is running, publish 300 s of healthy data (30 s at 10x speed)
python simulator.py --baseline 300 --speedup 10 --chain chain1 --machine 7
```

**2. Run the fault scenario and watch the alerts**

```bash
# terminal A
python monitor.py

# terminal B: healthy, then imbalance, jam and overheating
python simulator.py --chain chain1 --machine 7
```

With a real machine use `--calibrate 300`, as the manual explains.

### With hardware

1. **Wire and flash.** Wire the sensors as in [docs/USER_MANUAL.md](docs/USER_MANUAL.md). Open `smartpredict_esp32/smartpredict_esp32.ino`, set the Wi-Fi name and password, the broker address, `CHAIN_ID` and `MACHINE_NO`, and upload. Libraries: PubSubClient, OneWire, DallasTemperature.
2. **Start the broker** on the central computer.
3. **Calibrate each machine** while it runs healthy at its normal loads:
   `python monitor.py --calibrate 300 --chain chain1 --machine 7`
4. **Monitor** the whole plant: `python monitor.py`
5. **Read the alerts.** NORMAL, WARNING or ALARM, with chain, machine number, cause and readings.

## Data contract

Each node publishes to `smartpredict/<chain>/<machine>/data`:

```json
{"chain":"chain1","machine":7,"t":123456,"rms_g":0.0520,"temp_c":41.30,"current_a":2.40,"rpm":1450}
```

A sensor that is not wired is left out of the message. Full description: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Validation (simulated)

100 simulated machines (50 faulty, 50 healthy), each with its own load, noise and ambient drift. Thresholds and forest are trained on a fresh healthy baseline each time. Reproduce with `python benchmark.py` (writes `benchmark_results.csv`).

| System | Precision | Recall | Accuracy | Median detection time |
|---|---|---|---|---|
| Rules only | 100% | 76% | 88% | 10 s |
| Isolation Forest only | 100% | 52% | 76% | 24 s |
| Combined (default) | 100% | 86% | 93% | 14 s |

No false alarm in 50 healthy runs (3.3 h of normal operation). In the 20 stress runs at a load never seen in training, the balanced forest raised 6 alert episodes in 2 runs; use `--sensitivity conservative` when zero alerts at an unseen load matter more than catching the weakest faults.

## Known limits

- **All results are simulated.** They validate the logic and the pipeline, not performance on a real machine. Bench validation is described in [docs/BENCH_TEST_PROTOCOL.md](docs/BENCH_TEST_PROTOCOL.md).
- Combined mode detects 4 of 6 overload runs; the two misses are the weakest severities, where a 25–30 % current rise is inside the normal load band. A load setpoint from the drive is the next improvement.
- Subtle drift in several signals at once was detected in 1 of 6 runs.
- The Isolation Forest is now a real contributor (52 % recall alone; combined 86 % vs 76 % for rules alone), mainly on overload. The cost is the stress-run trade-off above: it can flag an operating point outside the calibrated load range.
- The prototype uses plain MQTT without authentication. A plant deployment needs TLS, credentials and network segmentation.
- The four signals suit motor-driven machines. Other machine types need other sensors.

## Safety

Use a clip-on clamp for current and never cut a live wire. Mains connections only by a qualified person, with a fuse and a residual-current device. Keep sensors and cables clear of moving parts.

## Tests

```bash
python -m unittest discover -v
```

## Documentation

- [User manual](docs/USER_MANUAL.md)
- [Architecture and data contract](docs/ARCHITECTURE.md)
- [Bench test protocol](docs/BENCH_TEST_PROTOCOL.md)
- Technical report and presentation: [add links]

## Team

[Member 1], [Member 2], [Member 3]

## License

MIT, see [LICENSE](LICENSE). Change the license if your team prefers another one.

# Architecture and data contract

## Overview

```
+---------+     +--------------+     +-------------+     +------------------+     +-------------------+
| Machine | --> | ESP32        | --> | MQTT broker | --> | Central monitor  | --> | Maintenance alert |
| sensors |     | edge node    |     | (Wi-Fi)     |     | rules + forest   |     | chain, machine,   |
|         |     | 1 kHz, JSON  |     | Mosquitto   |     | one state per    |     | cause, readings   |
+---------+     +--------------+     +-------------+     | machine          |     +-------------------+
                                                         +------------------+
```

| Stage | Component | Responsibility |
|---|---|---|
| Machine | Vibration, temperature, current and speed sensors | Measure the machine |
| Edge node | ESP32 | Sample at 1 kHz, compute features, add chain and machine number, send JSON each second |
| Network | MQTT broker (Mosquitto) over Wi-Fi | Carry the messages |
| Central monitor | `monitor.py` on the central computer | Per-machine rules and Isolation Forest, one state per machine, logging |
| Alert | Message on the central computer | Chain, machine number, cause and readings |

## What runs where

| On the ESP32, at each machine | On the central computer |
|---|---|
| Sampling, vibration RMS, temperature, current, speed | Per-machine rules and Isolation Forest |
| One JSON message per second with chain and machine number | Logging and the maintenance alert |
| Online or offline status (MQTT last will) | Calibration of each machine |

## Edge node firmware

Three FreeRTOS tasks, so that sampling is never disturbed by the network:

| Task | Core | Role |
|---|---|---|
| Sampler | 1 | Woken by a 1 kHz timer; reads the accelerometer and the current ADC; builds one window of 1000 samples per second |
| Network | 0 | Wi-Fi and MQTT connection, publishing, serial log |
| Temperature | 0 | DS18B20 conversion and read (kept away from the sampling core) |

- **Vibration** is the RMS of the alternating part of the three axes (gravity removed), computed from exact integer sums: `rms_g = sqrt(var_x + var_y + var_z) / LSB_per_g`. A window is accepted only if at least 90% of its samples were read.
- **Speed** is computed from pulse timestamps, which gives about 1 rpm resolution. No pulse means 0 rpm, which makes a stall visible.
- **Current** is the RMS of the alternating part of the ADC signal, scaled by `CURRENT_A_PER_V`.
- Windows pass from the sampler to the network task through a queue of 10; the oldest is dropped if it is full.
- If the accelerometer stops responding, the I2C bus is reset and the sensor re-initialized.

## Data contract

### Topics

| Topic | Direction | Content |
|---|---|---|
| `smartpredict/<chain>/<machine>/data` | Node to monitor | Readings with chain and machine number |
| `smartpredict/<chain>/<machine>/status` | Node to broker | `online` or `offline`, retained (last will) |
| `smartpredict/alerts/<chain>/<machine>` | Monitor to any subscriber | The maintenance alert as JSON, QoS 1 |

The monitor subscribes to `smartpredict/+/+/data`, which matches every machine of every chain.

### Data message (one per second)

```json
{"chain":"chain1","machine":7,"t":123456,"rms_g":0.0520,"temp_c":41.30,"current_a":2.40,"rpm":1450}
```

| Field | Type | Unit | Description |
|---|---|---|---|
| `chain` | text | | Production chain name |
| `machine` | integer | | Machine number in the chain |
| `t` | integer | ms | Time since the node started |
| `rms_g` | number | g | Vibration RMS, gravity removed |
| `temp_c` | number | °C | Housing temperature (left out if not available) |
| `current_a` | number | A | Motor current RMS (left out if not enabled) |
| `rpm` | number | rpm | Shaft speed (left out if not enabled) |

A sensor that is not wired is left out. Receivers must ignore fields they do not know. Messages without `chain` and `machine` are attributed by their topic, and then to chain `chain1`, machine `1`.

### Alert message

See [`examples/alert.example.json`](../examples/alert.example.json).

| Field | Content |
|---|---|
| `time` | Date and time to the second |
| `chain`, `machine` | Which production chain and which machine (the machine number is text) |
| `state` | `NORMAL`, `WARNING` or `ALARM` |
| `diagnosis` | The likely cause |
| `readings` | The measured values that exist: `rms_g`, `temp_c`, `current_a`, `rpm` |
| `anomaly_score` | The Isolation Forest score, or `null` |

An alert is issued when the overall state or the diagnosis of a machine changes, including the return to NORMAL.

## Central monitor

For every message: decode it and drop invalid values, identify the machine, update each signal's state with the rules and the persistence rule, score the pattern with the forest if the machine has a model, combine the states, derive the likely cause, log the reading, and issue an alert if the state or the cause changed.

**Per-machine files.** The monitor looks for `thresholds_<chain>_<machine>.json` and `model_<chain>_<machine>.joblib`, then for `thresholds.json` and `model.joblib`, then falls back to placeholder thresholds and rules only, with a warning.

**Thresholds** (`--calibrate`): warning = mean + max(4 σ, margin), alarm = mean + max(8 σ, margin), with margins of 50% and 100% of the mean for vibration, 20% and 40% for current, and 10 and 20 °C for temperature. Speed warns below 90% of the nominal speed and alarms below 60%. See [`examples/thresholds_chain1_7.example.json`](../examples/thresholds_chain1_7.example.json).

**Persistence.** A state is raised after N = 3 consecutive abnormal readings and cleared after M = 5 consecutive normal readings. States latch: ALARM stays until M normal readings arrive.

**Diagnosis**, tested in this order:

| Pattern | Likely cause |
|---|---|
| High current and low speed | Jam or stall |
| High current and high vibration | Overload with abnormal vibration |
| High current | Overload |
| Low speed | Speed drop (belt slip or supply problem) |
| High vibration and high temperature | Mechanical fault with heating (bearing?) |
| High vibration | Mechanical fault (imbalance, looseness, bearing wear) |
| High temperature | Overheating (cooling or ventilation problem) |
| None of the above | Normal |

**Isolation Forest.** Features are the 5-second rolling mean of each signal, the rolling standard deviation of vibration, and (when the baseline supports it) the rolling mean of a **load-normalised current residual**: current predicted from vibration, speed and temperature, so a normal load change cancels and an overload does not. 200 trees. Thresholds are calibrated from **out-of-fold** healthy scores (5 contiguous folds): warning = 99.5th percentile + 0.5 IQR, alarm = 99.5th percentile + 2 IQR, raised until the persistence rule produces no false episode on the held-out baseline. `--sensitivity conservative|balanced|aggressive` changes those margins. The forest goes through the same persistence rule; because its features are already smoothed over 5 seconds, its clearing counter is shortened. When it raises a state it names the signal that deviates most. The overall state is the worse of the rules and the forest. A sensor that drops out for up to 2 samples is held; a longer gap invalidates the window instead of freezing the detector.

**Logging.** Per machine and run: a CSV of every reading and an events file (`STATE_CHANGE` and `MARK`). All alerts also go to `runs/alerts.jsonl`.

## Reliability

1. Sampling is never blocked by Wi-Fi (own task, own core).
2. Online or offline status through the MQTT last will.
3. A machine without a model falls back to rules only, and the monitor says so.
4. Bad or missing readings are ignored, not fatal.
5. A down central system never stops the monitoring; alerts are also written to a local file.

## Industrial version (proposed, not tested)

| Layer | Content |
|---|---|
| Field | Industrial vibration, temperature and current sensors |
| Edge gateway | One per area: filtering, features, local rules |
| Plant network | MQTT or OPC UA behind a firewall and a DMZ |
| Platform | Historian, analytics and alert engine |
| Users | SCADA, mobile alerts, KPI reports and CMMS work orders |

Findings recorded on CMMS work orders would close the loop by recalibrating thresholds and models.

## Security

The prototype uses plain MQTT with no authentication or encryption, which is acceptable only on an isolated test network. A deployment needs TLS, a user and credentials for every node, access rules on the broker, and network segmentation with a firewall between the plant network and the IT network.

## Scalability

One message per second per machine is small for an MQTT broker. The limit is the Isolation Forest: about 10 ms per scored reading on the development computer, so one core scores roughly 100 machines at 1 Hz. Larger installations should score in batches, use several processes, or score on the edge gateway. Re-measure on the target hardware.

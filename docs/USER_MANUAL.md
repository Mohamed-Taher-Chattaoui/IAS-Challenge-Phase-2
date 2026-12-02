# User manual

How to set up and run SmartPredict. The five main steps are: **wire and flash, start the broker, calibrate, monitor, read the alerts.**

## 1. What you need

| Item | Requirement |
|---|---|
| Node hardware, per machine | One ESP32 board, an accelerometer (MPU6050 or ADXL345), a DS18B20 temperature probe, an SCT-013 current clamp with its conditioning circuit, and an IR or Hall speed sensor |
| Central computer | Runs Mosquitto and Python 3.9+, on the same network as the nodes |
| Network | A Wi-Fi network shared by the nodes and the central computer |

You can start with fewer sensors: enable only the ones you have wired (see step 4).

## 2. Install the software

1. Install the Arduino IDE and add the ESP32 board package. Select the board **ESP32 Dev Module**.
2. In the Arduino Library Manager install **PubSubClient**, **OneWire** and **DallasTemperature**.
3. On the central computer install the **Mosquitto** broker.
4. On the central computer install the Python packages: `pip install -r requirements.txt` (paho-mqtt, scikit-learn, numpy).
5. Keep the Python files together in one folder.

## 3. Wire the prototype

| Signal | ESP32 pin | Notes |
|---|---|---|
| Accelerometer SDA | GPIO21 | I2C data |
| Accelerometer SCL | GPIO22 | I2C clock |
| Accelerometer power | 3V3, GND | MPU6050: AD0 to GND (address 0x68). ADXL345: SDO to GND (address 0x53) |
| DS18B20 data | GPIO4 | 4.7 kΩ pull-up to 3V3 |
| Current clamp output | GPIO34 | After the burden and bias circuit. Must be an ADC1 pin (GPIO32 to 39) |
| Speed sensor | GPIO27 | Interrupt input |
| Status LED | GPIO2 | On while connected to the broker |

**Mounting.** Fix the accelerometer rigidly on the bearing housing or frame (stud, epoxy or bracket; not double-sided tape). Press the temperature probe against the housing. Keep the I2C wires short (below about 30 cm). Fix all cables clear of moving parts.

**Current clamp circuit.** The clamp is a current transformer. Convert its output current to a voltage with a burden resistor, and centre the signal at 1.65 V with two 10 kΩ resistors from 3.3 V to ground plus a 10 µF capacitor from their junction to ground. For a clamp with a current output of ratio N (for example 100 A to 50 mA, N = 2000), choose the burden as `R = 1.65 V / (I_peak / N)` with I_peak the largest expected peak current, which gives about 22 Ω for a machine of up to 100 A. In the firmware, `CURRENT_A_PER_V = N / R`. For the 30 A / 1 V clamp, which has the burden built in, it is 30.

## 4. Configure and flash the node

1. Open `smartpredict_esp32/smartpredict_esp32.ino`.
2. In the settings block at the top set the Wi-Fi name and password, the broker address (the central computer), `CHAIN_ID` and `MACHINE_NO`. **Every machine needs a different pair.**
3. Set `ACCEL_TYPE` (1 = MPU6050, 2 = ADXL345), and set `USE_TEMP`, `USE_CURRENT` and `USE_SPEED` to 1 for each sensor that is wired.
4. Upload, then open the serial monitor at 115200 baud.
5. Check the startup lines: the node banner, the chain and machine number, the accelerometer initialization reported as ok, and then one CSV line per second (`t_ms,rms_g,temp_c,current_a,rpm,overruns,i2c_err`).

If the accelerometer line says FAILED, check the wiring and the I2C address. If `i2c_err` is above zero in every line, the accelerometer is not responding. The message `MQTT: connecting... ok` shows that the node reached the broker, and the onboard LED stays on while the connection is up.

## 5. Start the broker

Run Mosquitto on the central computer. The nodes publish to it and the monitor listens to it.

## 6. Calibrate each machine

Calibration teaches the system what healthy looks like for one machine. Make sure its node is publishing, run the machine healthy at the loads it really sees, and run:

```bash
python monitor.py --calibrate 300 --chain chain1 --machine 7
```

The monitor listens to that machine only for 300 seconds, prints the rule thresholds, and trains the Isolation Forest. It creates `thresholds_chain1_7.json` and `model_chain1_7.joblib`, and keeps the baseline in `runs/`. Use at least 300 seconds. **Repeat for every machine**, and again when the machine, its load or its ambient conditions change, or after a repair that changes its normal behaviour.

## 7. Monitor

On the central computer run:

```bash
python monitor.py
```

The monitor prints the topic it listens to and where alerts go. When the first message of a machine arrives it prints a `[new machine]` block that says which thresholds and which mode it uses: **COMBINED** means rules plus Isolation Forest, **RULES ONLY** means no model was found for that machine. Then it prints one line per reading.

Useful options: `--rules-only` (ignore the forest), `--central-url URL` (also post every alert as JSON), `--n` and `--m` (persistence), `--label` (name of the run), and `--sensitivity conservative|balanced|aggressive` (how close to the learned healthy envelope the forest must stay; `balanced` is the default). Run `python monitor.py --help` for all of them.

## 8. Read the alerts

| State | Meaning | What to do |
|---|---|---|
| NORMAL | All signals inside the learned limits | Nothing |
| WARNING | A signal stayed abnormal for 3 readings | Inspect the machine |
| ALARM | Severe or persistent | Act now |

Each change of state produces a maintenance alert with the **production chain, machine number, state, cause and readings**, shown on screen, saved in `runs/alerts.jsonl`, and published on `smartpredict/alerts/<chain>/<machine>`. Suggested first checks:

| Likely cause | First checks |
|---|---|
| Jam or stall | Blockage in the driven equipment, seized bearing or coupling, load far above normal |
| Overload | Load level, belt tension, product build-up, supply voltage |
| Speed drop (belt slip or supply problem) | Belt or coupling slip, drive settings, supply voltage |
| Mechanical fault (imbalance, looseness, bearing wear) | Mounting bolts, balance of rotating parts, bearings, alignment |
| Mechanical fault with heating | Bearing condition and lubrication, then the mechanical checks |
| Overheating | Ventilation, blocked filters or fins, ambient temperature |
| Unusual pattern (Isolation Forest) | Compare the readings with the baseline, and inspect the signal that the alert names |

The cause is a **likely** cause that guides the technician. Confirm it by inspection.

## 9. Test faults and keep records

1. Record a healthy baseline first, and calibrate.
2. Start a labelled run: `python monitor.py --label imbalance`
3. Type `m` and Enter at the moment you introduce the fault (`m 7` marks machine 7 only).
4. Compare detection time and false alerts in the CSV files in `runs/`. Detection time = time of the first `STATE_CHANGE` event after the `MARK` event, minus the time of the `MARK`.
5. Add `--rules-only` to compare with the combined mode.
6. Replay a recorded run offline: `python iforest.py eval --model model_chain1_7.joblib --data "runs/imbalance_*.csv"`

The full bench procedure is in [BENCH_TEST_PROTOCOL.md](BENCH_TEST_PROTOCOL.md).

## 10. Troubleshooting

| Symptom | Likely cause | Action |
|---|---|---|
| No alert and no data at all | Wi-Fi name, broker address, chain or machine number wrong | Check the settings block, the broker, and that node and computer share the network |
| The monitor shows no machine | The node is not publishing, or the topic does not match | Check the node's serial output and the topic `smartpredict/<chain>/<machine>/data` |
| Sensor init FAILED on serial | I2C wiring or address | Check SDA, SCL, power and the address pin |
| `i2c_err` above zero | Loose wire or wrong sensor type | Check the wires and `ACCEL_TYPE` |
| Rules-only warning for a machine | The machine has no model | Calibrate that machine |
| "The Isolation Forest is not scoring" | Live data lacks a signal the model was trained with | Enable the missing sensor, or recalibrate without it |
| Too many alerts | Calibration did not cover all normal loads | Recalibrate across all normal loads |
| Temperature missing | DS18B20 not found | Check the wiring and the 4.7 kΩ pull-up |

## 11. Safety

1. Use a clamp sensor for current. Never cut live wires.
2. Mains connections only by a qualified person.
3. Protect the supply with a fuse and a residual-current device.
4. Keep sensors and wires clear of moving parts.
5. Stop and isolate the machine before mounting or moving a sensor.
6. On a test bench, apply loads and faults gradually, with a stop within reach.

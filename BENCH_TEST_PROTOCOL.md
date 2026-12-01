# Bench test protocol

The simulation benchmark validates the logic. This protocol validates the **real node on a real machine**. Fill in the results sheet at the end and copy it into the report (the hardware validation section).

## Equipment

| Item | Purpose |
|---|---|
| A small motor-driven machine on a rigid base | Machine under test |
| The edge node with its sensors, powered and on Wi-Fi | Measurement |
| The central computer with the broker and the monitor | Detection and alerts |
| A disc, pulley or coupling with a threaded hole, and small masses (washers, bolts) | Imbalance |
| Tools to loosen and re-tighten the mounting bolts | Loose mount |
| A hair dryer or heat gun, and a piece of cardboard | Overheating, blocked ventilation |
| A friction brake (cloth and clamp) or a braking device | Gradual overload and jam |
| A switched power strip, a fuse and a residual-current device | Safe supply |
| A multimeter, a stopwatch and a camera | Checks and records |

## Preparation

1. Check the safety items in [USER_MANUAL.md](USER_MANUAL.md#11-safety) and agree who handles the mains side.
2. Mount the accelerometer rigidly and the temperature probe on the housing. Fix all cables clear of moving parts.
3. Set `CHAIN_ID` and `MACHINE_NO`, flash the firmware, and confirm that the serial output shows the accelerometer initialized and one line per second with `i2c_err` at zero.
4. Start the broker, and confirm that the monitor shows the machine after its first message.
5. Run the machine healthy at every load level it will see during the tests, and calibrate for at least 300 s: `python monitor.py --calibrate 300 --chain chain1 --machine 7`.
6. Note the baseline statistics that the calibration prints, and photograph the set-up.

## Procedure for each test

1. Start a labelled run, for example `python monitor.py --label imbalance`.
2. Let the machine run normally for at least 2 minutes. The state must stay NORMAL.
3. Type `m` and Enter at the moment the fault is introduced, and note the time.
4. Introduce the fault gradually, as in the table below, with a stop within reach.
5. Note the time of the first WARNING and the first ALARM, and the cause named.
6. Hold the fault for at least 2 minutes, then remove it and note when the state returns to NORMAL.
7. Stop the run. **Repeat each fault test three times.**

| Test | Fault introduction | What to watch |
|---|---|---|
| T0 Healthy period | None, for at least 30 minutes at the normal loads | No alert; count any false alert |
| T1 Imbalance | Fix a small mass to the disc, then increase it in steps | Vibration rises; cause: mechanical fault |
| T2 Loose mount | Loosen the mounting bolts a little at a time | Vibration rises |
| T3 Overheating | Block the ventilation or warm the housing gradually | Temperature rises; cause: overheating |
| T4 Overload | Apply the brake gradually | Current rises, speed falls slightly |
| T5 Jam | Apply the brake until the shaft nearly stops, for a short time only | Current rises, speed falls; cause: jam or stall |

## Data to record

| Record | Source |
|---|---|
| Readings and states per second | CSV file of the run in `runs/` |
| `MARK` and `STATE_CHANGE` times | The events file of the run |
| Alerts | `runs/alerts.jsonl` |
| Fault description and severity | Your test sheet: what was done, how much, when |
| Photos and the serial log | Camera and serial monitor |

## Analysis

1. **Detection time** = time of the first `STATE_CHANGE` event after the `MARK`, minus the time of the `MARK`.
2. Count the false alerts in the healthy period and before each `MARK`, and compute the rate per hour.
3. Compare the cause named with the fault introduced.
4. Replay each run with the rules only (`--rules-only`) and compare with the combined mode.
5. Enter the results below, and discuss any difference from the simulation.

## Proposed acceptance criteria

No false alert in the healthy period; every injected fault of moderate or higher severity detected in each repetition; the chain name and machine number correct in every alert; the detection times recorded. Confirm or adjust these before the tests.

## Results sheet

Machine, rating and sensors used: [fill in]. Date: [fill in].

| Test | Repetition | Fault introduced (what, how much) | Detected | Detection time (s) | Cause named | Notes |
|---|---|---|---|---|---|---|
| T0 Healthy, [30] min | | None | [ ] | n/a | [ ] | False alerts: [ ] |
| T1 Imbalance | 1 | [ ] | [ ] | [ ] | [ ] | [ ] |
| T1 Imbalance | 2 | [ ] | [ ] | [ ] | [ ] | [ ] |
| T1 Imbalance | 3 | [ ] | [ ] | [ ] | [ ] | [ ] |
| T2 Loose mount | 1 to 3 | [ ] | [ ] | [ ] | [ ] | [ ] |
| T3 Overheating | 1 to 3 | [ ] | [ ] | [ ] | [ ] | [ ] |
| T4 Overload | 1 to 3 | [ ] | [ ] | [ ] | [ ] | [ ] |
| T5 Jam | 1 to 3 | [ ] | [ ] | [ ] | [ ] | [ ] |

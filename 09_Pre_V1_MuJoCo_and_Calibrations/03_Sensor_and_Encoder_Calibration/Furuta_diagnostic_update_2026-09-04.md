# Furuta direction-response diagnostic update

The live package at `C:\Users\Neil Christian\Desktop\Furuta_Coupled_Validation` now includes three new powered diagnostic profiles while retaining the original forward profile:

| Profile | First pulse | Second pulse |
|---|---:|---:|
| `positive` | +100 PWM, 0.75–0.95 s | none |
| `negative` | −100 PWM, 0.75–0.95 s | none |
| `reversed` | −100 PWM, 0.75–0.95 s | +100 PWM, 2.00–2.20 s |
| `forward` | +100 PWM, 0.75–0.95 s | −100 PWM, 2.00–2.20 s |

Each collection now checks for `COUPLED_V3`, verifies theta zero count 2832 and theta direction −1, records a motor-off rest preflight, validates pulse timing and direction, and saves raw counts plus calibrated positions and derived velocities. Interrupted recordings remain marked incomplete.

## Verification

- Offline Python tests passed for all four pulse schedules, timing/sign rejection, rest checks, calibrated-angle conversion, diagnostic JSON, and five plots.
- The four installed files match the tested staging copies byte-for-byte by SHA-256.
- The Arduino source was not compiled by Codex because the sandbox denied Arduino CLI access to its platform directory. Arduino IDE's Verify/upload step is therefore still required.
- No powered motor test or firmware upload was performed.

## Run order

With motor power off, open and upload `firmware\firmware.ino` in Arduino IDE. Close Serial Monitor. Reset the arm near theta zero, leave both joints free, and let the pendulum settle downward before each independent test.

```powershell
cd "$HOME\Desktop\Furuta_Coupled_Validation"
python coupled.py collect --profile positive
python coupled.py collect --profile negative
python coupled.py collect --profile reversed
```

Type `RUN` when each command asks. Reset and settle the mechanism between commands. See `DIAGNOSTIC.md` in the package for safety limits, acceptance checks, saved files, and the comparison command.

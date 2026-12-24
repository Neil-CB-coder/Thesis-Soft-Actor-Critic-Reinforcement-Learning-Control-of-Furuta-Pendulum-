AUTOMATED THETA IDENTIFICATION

This package automates the next Furuta validation stage.

What it identifies
------------------
1. Effective motor torque gain:
       tau = K_tau * normalized_PWM
2. Effective theta viscous damping:
       torque_damping = -b_theta * theta_dot

Already carried forward
-----------------------
Alpha damping from the completed alpha free-decay stage:
    b_alpha = 0.001543 N*m*s/rad

Hardware test
-------------
- Rotating arm: FREE
- Pendulum: physically SECURED in the DOWNWARD position
- 24 V motor supply: ON for the test
- Keep the arm path clear

The Arduino automatically applies:
    0.00-0.75 s : 0
    0.75-0.95 s : +100 logical PWM
    0.95-2.00 s : 0
    2.00-2.20 s : -100 logical PWM
    2.20-4.00 s : 0

Logical convention:
    +PWM -> CCW from above -> +theta
    -PWM -> CW from above  -> -theta

Before upload
-------------
In arduino_theta_identification_auto.ino replace:
    THETA_ZERO_COUNT = 0
with the calibrated theta zero count.

THETA_DIRECTION is already -1.0.
MOTOR_DIRECTION is already -1.

Before running Python
---------------------
In validation_runner_theta_auto.py set:
    SERIAL_PORT = "COM4"
to the Arduino Nano COM port.

Install:
    python -m pip install numpy pyserial mujoco

Run:
    python validation_runner_theta_auto.py

What Python does automatically
------------------------------
1. Compiles/checks MuJoCo XML.
2. Opens the Nano serial port.
3. Sends START_THETA.
4. Records the full hardware response.
5. Rejects unsafe/insufficient trials.
6. Sweeps effective torque gain and theta damping.
7. Performs a finer 2-D search around the best coarse result.
8. Calculates theta and theta-dot RMSE.
9. Saves the full sweep and aligned trajectories.
10. Writes furuta_validation_candidate.xml.

Reuse the same hardware recording
---------------------------------
Set:
    REUSE_HARDWARE_DATA = True
and rerun the Python script.

Important modeling note
-----------------------
The fitted torque gain is an EFFECTIVE mapping for the current
24 V supply + DRV8871 + motor + gearbox setup. It is not assumed
to be the motor's datasheet torque constant.

The theta-identification XML welds the pendulum to the arm to
match the physically secured pendulum. The normal candidate model
does not contain that weld.

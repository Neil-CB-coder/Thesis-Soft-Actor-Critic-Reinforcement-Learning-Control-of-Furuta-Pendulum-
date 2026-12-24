FULL COUPLED HARDWARE-vs-MUJOCO VALIDATION

Goal
----
Validate the fixed identified Furuta model with BOTH joints free.

Current identified model:
    b_alpha = 0.001543 N*m*s/rad
    b_theta = 0.318551 N*m*s/rad
    K_tau   = 0.185793 N*m per normalized command

This stage does NOT automatically retune those parameters.

Physical setup
--------------
Rotating arm : FREE
Pendulum     : FREE
Pendulum     : initially hanging DOWN and still
24 V supply  : ON
Arm path     : CLEAR

The automated pulse sequence is:
    0.00-0.75 s : 0
    0.75-0.95 s : +100 PWM
    0.95-2.00 s : 0
    2.00-2.20 s : -100 PWM
    2.20-5.00 s : 0

Safety:
    motor shuts off if |theta| >= 30 deg

The Python runner performs THREE independent physical trials.
It asks you to reset the arm and let the pendulum settle between trials.

Before uploading Arduino
------------------------
Open:
    arduino_coupled_validation_auto.ino

Replace:
    int THETA_ZERO_COUNT = 0;

with your calibrated theta zero count.

The known settings are already:
    THETA_DIRECTION = -1.0
    MOTOR_DIRECTION = -1
    TEST_PWM = 100

Alpha sign
----------
The Arduino logs alpha relative to the starting downward position in
the raw AS5600-positive direction.

In validation_runner_coupled_auto.py, set:
    ALPHA_DIRECTION = 1.0
or:
    ALPHA_DIRECTION = -1.0

Use the SAME alpha direction convention that you used during the
successful alpha-damping identification.

Before running Python
---------------------
Set:
    SERIAL_PORT = "COM4"
to your Nano's actual COM port.

Install dependencies if needed:
    python -m pip install numpy pyserial mujoco matplotlib

Close Arduino Serial Monitor before running Python.

Run:
    python validation_runner_coupled_auto.py

Outputs
-------
coupled_validation_results/
    hardware_coupled_trial1.csv
    hardware_coupled_trial2.csv
    hardware_coupled_trial3.csv

    simulation_coupled_trial1.csv
    simulation_coupled_trial2.csv
    simulation_coupled_trial3.csv

    aligned_coupled_trial1.csv
    aligned_coupled_trial2.csv
    aligned_coupled_trial3.csv

    coupled_trial1_theta.png
    coupled_trial1_alpha.png
    coupled_trial1_theta_dot.png
    coupled_trial1_alpha_dot.png
    ... same for trials 2 and 3 ...

    coupled_validation_summary.csv

What is compared
----------------
RMSE is calculated separately for:
    theta
    alpha
    theta_dot
    alpha_dot

Do not combine these four RMSE values into one number because the
states have different units.

If pulse validation is acceptable
---------------------------------
The next stage is a stronger swing-up-style excitation with both
joints free. That will test the model over a wider nonlinear operating
range before returning to SAC training.

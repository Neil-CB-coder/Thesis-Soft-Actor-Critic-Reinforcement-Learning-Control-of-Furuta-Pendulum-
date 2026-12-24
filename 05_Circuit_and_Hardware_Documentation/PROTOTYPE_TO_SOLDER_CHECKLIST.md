# Prototype-to-solder checklist

Keep the low-current logic on a breadboard until every item below passes. Do not put the motor-current path on a breadboard at any stage.

- Both AS5600 encoders are detected without intermittent I2C faults.
- Theta reads zero near count 2832 and uses direction -1.
- Alpha reads upright near count 876 and downward near count 2924.
- Clockwise alpha movement is positive from the agreed front view.
- Stationary velocity estimates remain acceptably close to zero.
- The Nano sustains 100 Hz telemetry without missed or malformed frames.
- The motor remains disabled during startup and communication loss.
- The 60 ms command watchdog stops PWM.
- The 20-degree Pi limit and 25-degree Nano limit stop the test.
- Positive and negative low-PWM motor directions match the calibration.
- The physical emergency stop removes DRV8871 motor power.
- At least ten guarded commissioning runs complete without loose-wire faults or resets.

After these checks, transfer the circuit to soldered perfboard or a PCB using sockets or headers for the Nano and pluggable terminals for the motor, PSU, and encoders. Add strain relief so pendulum movement cannot pull on solder joints.

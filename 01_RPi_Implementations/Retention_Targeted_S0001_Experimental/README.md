# Experimental Retention RPi Package

This package contains the selected one-step V20/V11 retention candidate. It is **not a replacement** for V20 or V11. Expanded simulation achieved 100% capture and 0% theta-limit terminations, but unweighted upright mean balance was 7.648 s, below the predefined 8 s gate.

Use staged commissioning only: monitor, self-test, 100 PWM, 150 PWM, 200 PWM, then 255 PWM. Stop immediately for unexpected motion, encoder drift, repeated rotation, or theta-guard activation. Keep the existing universal Nano guard firmware unchanged.

The controller retains the V11 two-command delay observation and therefore requires the seven-state actor included here.

# V8 hardware deployment: Raspberry Pi 5 and STM32F103C8T6

The Raspberry Pi 5 runs the deterministic V8 SAC actor at 100 Hz. The STM32 reads the encoders, applies PWM to the DRV8871, and independently enforces the watchdog and motion limits.

The old `firmware_v8_sac` folder targets the retired Arduino Nano and is retained only as an archive. Do not upload it to the STM32.

## Active files

- `firmware_stm32f103c8t6/firmware_stm32f103c8t6.ino`: active STM32 firmware
- `firmware_stm32f103c8t6/compiled/`: compile-verified BIN, HEX, and ELF images
- `WIRING_STM32_RPI5.md`: locked pin map and wiring order
- `UPLOAD_STM32_USB_UART.md`: primary USB-to-UART upload procedure
- `UPLOAD_STM32_FIRMWARE.md`: alternative ST-Link upload procedure
- `OPEN_STM32_FIRMWARE.bat`: opens the active sketch in Arduino IDE
- `BOARD_BUILD_SETTINGS.md`: Arduino IDE/CLI target settings
- `raspberry_pi_5/actor_v8_step260000.npz`: 255 KB deterministic actor
- `raspberry_pi_5/rpi5_controller_v8.py`: inference, state estimation, safeguards, and logging
- `raspberry_pi_5/config_hardware_rpi5.json`: calibration and commissioning limits
- `raspberry_pi_5/README_RPI5.md`: Raspberry Pi OS setup and commands

## Locked calibration

- Theta zero count: `2832`
- Theta direction: `-1`
- Alpha upright zero count: `876`
- Alpha downward count: `2924`
- Alpha direction: clockwise-positive from the agreed front view
- Motor direction: `-1`
- Control/telemetry rate: `100 Hz`
- UART: `115200 baud`

The actor receives `[theta/theta_limit, sin(alpha), cos(alpha), theta_dot/400 deg/s, alpha_dot/800 deg/s]`.

## Locked pin map

| Function | STM32 pin |
|---|---|
| DRV8871 IN1 | PA0 |
| DRV8871 IN2 | PA1 |
| TCA9548A SCL | PB6 |
| TCA9548A SDA | PB7 |
| Raspberry Pi UART TX | PA9 |
| Raspberry Pi UART RX | PA10 |
| ST-Link SWDIO | PA13 |
| ST-Link SWCLK | PA14 |

## Commissioning safeguards

- PWM is capped at `+/-60` in the Pi controller and STM32 firmware.
- The Pi stops at `+/-20 degrees` theta; the STM32 independently stops at `+/-25 degrees`.
- The STM32 stops after 60 ms without a valid Pi command.
- The STM32 hardware watchdog resets the controller after 250 ms if firmware or I2C becomes unresponsive.
- Arming requires theta near zero and alpha near downward.
- The motor starts disabled and returns to zero for command, encoder, or communication faults.
- The first actor run is limited to two seconds and requires the local phrase `RUN V8 COMMISSIONING`.

These limits verify wiring, signs, timing, velocity estimation, and the initial actor response. They do not permit the full V8 swing-up trajectory, which used roughly 255 PWM and about 88 degrees of theta travel in simulation.

## Order of work

1. Follow `WIRING_STM32_RPI5.md` with the motor PSU off.
2. Program the STM32 through the USB-to-UART factory bootloader using `UPLOAD_STM32_USB_UART.md`.
3. Prepare Raspberry Pi OS 64-bit using `raspberry_pi_5/README_RPI5.md`.
4. Run the Pi actor self-test without hardware.
5. Run the motor-off monitor and verify angles and velocities.
6. Review the telemetry before powering the motor.
7. Run the two-second commissioning policy test and inspect its saved log.

The actor runtime uses only NumPy and PySerial. A SAC replay buffer is not used during deployment. Hardware fine-tuning, if performed later, will use a separate bounded replay buffer on the Raspberry Pi or external storage.

The STM32 firmware has been compile-verified for the Generic F103C8Tx target with the official STM32duino 3.0.0 core. See `BOARD_BUILD_SETTINGS.md` for the complete target string and memory report.

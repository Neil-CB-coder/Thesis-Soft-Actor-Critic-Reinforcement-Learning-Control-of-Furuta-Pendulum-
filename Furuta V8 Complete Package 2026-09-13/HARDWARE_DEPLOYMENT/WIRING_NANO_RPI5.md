# Furuta V8 active wiring: Arduino Nano and Raspberry Pi 5

The Arduino Nano is the selected final low-level controller. The Raspberry Pi 5 runs the SAC actor and later online-learning process. Keep the motor PSU disconnected until the motor-off checks pass.

## System layout

`Raspberry Pi 5 <USB serial> Arduino Nano <I2C> TCA9548A <channels 0/1> two AS5600 encoders`

`Arduino Nano <D9/D10 PWM> DRV8871 <OUT1/OUT2> DC motor`

## Power and ground

- Power the Raspberry Pi from its proper USB-C supply.
- Connect the Nano to a Raspberry Pi USB port using the Nano's normal USB cable. This provides power and serial communication.
- Power the TCA9548A and the two AS5600 modules from the Nano `5V` pin for the existing 5 V encoder bus.
- Connect Nano GND, TCA9548A GND, both AS5600 grounds, DRV8871 GND, and motor-PSU negative together.
- Never power the motor or the DRV8871 `VM` input from the Nano.
- Route motor current directly between the PSU, DRV8871, and motor. Do not route it through a breadboard or Nano ground trace.

## Nano to TCA9548A

| Arduino Nano | TCA9548A | Purpose |
|---|---|---|
| A5 | SCL | I2C clock |
| A4 | SDA | I2C data |
| 5V | VIN/VCC | Encoder-bus supply |
| GND | GND | Common ground |

Keep TCA9548A address pins `A0`, `A1`, and `A2` low/GND so the firmware address remains `0x70`. If `RST` is exposed and the breakout does not already pull it high, connect it to VCC.

## Theta AS5600 on TCA channel 0

| TCA9548A channel 0 | Theta AS5600 |
|---|---|
| SC0 / SCL0 | SCL |
| SD0 / SDA0 | SDA |
| 5V | VCC |
| GND | GND |
| GND | DIR |

Leave the AS5600 `OUT` pin disconnected. The theta software calibration remains zero count `2832` with direction `-1`.

## Alpha AS5600 on TCA channel 1

| TCA9548A channel 1 | Alpha AS5600 |
|---|---|
| SC1 / SCL1 | SCL |
| SD1 / SDA1 | SDA |
| 5V | VCC |
| GND | GND |
| GND | DIR |

Leave the AS5600 `OUT` pin disconnected. The alpha calibration remains upright count `876`, downward count `2924`, and clockwise-positive from the agreed front view.

## Nano to DRV8871

| Arduino Nano | DRV8871 | Purpose |
|---|---|---|
| D9 | IN1 | PWM/direction input 1 |
| D10 | IN2 | PWM/direction input 2 |
| GND | GND | Common logic reference |

## Motor power stage

| Hardware | DRV8871 |
|---|---|
| Fused PSU positive | VM |
| PSU negative | GND |
| DC motor lead 1 | OUT1 |
| DC motor lead 2 | OUT2 |

Place the physical emergency-stop switch in series with the PSU-positive wire feeding `VM`. Keep these wires short and mechanically secured. Do not connect them through the breadboard.

## Raspberry Pi connection

Use USB rather than Raspberry Pi GPIO UART:

| Raspberry Pi 5 | Arduino Nano |
|---|---|
| USB port | Nano USB connector |

The Nano will normally appear as `/dev/ttyUSB0` for CH340/FTDI-based boards or `/dev/ttyACM0` for some USB implementations. Use `/dev/serial/by-id/...` for the final persistent configuration.

Do not also connect the Nano `TX`, `RX`, `5V`, or `VIN` pins to the Raspberry Pi header.

## Breadboard boundary

The breadboard may carry the Nano, TCA9548A, encoder power, I2C, and DRV8871 input signals. The following must remain off the breadboard:

- Motor PSU positive and negative current path
- DRV8871 VM and motor-output current path
- Motor leads
- Emergency-stop and fuse wiring

## Bring-up order

1. Motor PSU disconnected: verify continuity and absence of shorts.
2. Power Nano and encoders by USB: verify both raw encoder counts.
3. Verify theta and alpha zero positions and directions.
4. Verify 100 Hz telemetry and velocities through Nano USB serial.
5. Test command timeout and theta cutoff with motor power still off.
6. Connect the motor PSU through the emergency stop and fuse.
7. Perform a brief low-PWM direction test.
8. Repeat the guarded two-second commissioning test.
9. Solder or move to perfboard only after all checks pass repeatedly.

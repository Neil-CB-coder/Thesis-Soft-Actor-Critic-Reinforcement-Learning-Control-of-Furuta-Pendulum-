# Furuta V8 wiring: STM32F103C8T6 and Raspberry Pi 5

This is the locked pin map for the new controller. Leave the motor PSU off while wiring and while first testing encoder telemetry.

## Connection overview

`Raspberry Pi 5 <UART> STM32F103C8T6 <I2C> TCA9548A <channels 0/1> two AS5600 encoders`

`STM32F103C8T6 <two PWM pins> DRV8871 <OUT1/OUT2> DC motor`

The USB-to-UART adapter temporarily replaces the Raspberry Pi connection on PA9/PA10 only while firmware is being uploaded.

## Common ground and power rules

- Connect STM32 GND, TCA9548A GND, both AS5600 GND pins, DRV8871 GND, Raspberry Pi GND, and PSU negative to a common ground.
- Carry motor current directly between the PSU and DRV8871. Do not route motor current through the Raspberry Pi, STM32, encoder, or breadboard ground wiring.
- Power the Raspberry Pi from its own proper USB-C supply.
- Power the STM32 through one supported regulated input only. Never connect the motor supply voltage directly to the STM32 or Raspberry Pi.
- Use 3.3 V for all STM32, Raspberry Pi UART, TCA9548A, and AS5600 logic.

## STM32 to DRV8871

| STM32F103C8T6 | DRV8871 | Purpose |
|---|---|---|
| PA0 | IN1 | TIM2 channel 1 PWM |
| PA1 | IN2 | TIM2 channel 2 PWM |
| GND | GND | Common logic ground |

The DRV8871 logic inputs accept the STM32's 3.3 V logic. Motor power remains connected to the DRV8871 power stage, not to the STM32.

| Motor-power connection | DRV8871 |
|---|---|
| PSU positive | VM / motor-supply positive |
| PSU negative | GND |
| DC motor lead 1 | OUT1 |
| DC motor lead 2 | OUT2 |

If the physical motor direction is reversed, keep the wiring fixed and verify the configured motor sign before changing anything. Do not swap motor leads during a powered test.

## STM32 to TCA9548A and AS5600 encoders

| STM32F103C8T6 | TCA9548A | Purpose |
|---|---|---|
| PB6 | SCL | I2C1 clock |
| PB7 | SDA | I2C1 data |
| 3.3V | VIN/VCC | Logic supply |
| GND | GND | Common ground |

- TCA channel 0 remains the theta AS5600.
- TCA channel 1 remains the alpha AS5600.
- Power the I2C side at 3.3 V or use a bidirectional level shifter. Confirm with a meter that SDA and SCL idle near 3.3 V, never 5 V.

### TCA9548A channel 0 to theta AS5600

| TCA9548A channel 0 | Theta AS5600 |
|---|---|
| SC0 / SCL0 | SCL |
| SD0 / SDA0 | SDA |
| 3.3 V | VCC |
| GND | GND |

### TCA9548A channel 1 to alpha AS5600

| TCA9548A channel 1 | Alpha AS5600 |
|---|---|
| SC1 / SCL1 | SCL |
| SD1 / SDA1 | SDA |
| 3.3 V | VCC |
| GND | GND |

Tie the `DIR` pin of each AS5600 to GND so it cannot float. Encoder direction is handled by the locked software signs. Leave each AS5600 `OUT` pin disconnected because the firmware reads the angle over I2C.

## Raspberry Pi 5 runtime UART

| Raspberry Pi 5 header | STM32F103C8T6 | Direction |
|---|---|---|
| Pin 8, GPIO14/TXD | PA10, USART1 RX | Pi to STM32 |
| Pin 10, GPIO15/RXD | PA9, USART1 TX | STM32 to Pi |
| Pin 6, GND | GND | Common ground |

Both devices use 3.3 V UART levels, so no level shifter is required. Do not connect the Pi's 5 V pin to an STM32 signal or 3.3 V pin. The runtime controller uses `/dev/serial0` at 115200 baud.

Do not connect the Raspberry Pi and USB-to-UART adapter to PA9/PA10 at the same time. Both contain active transmit outputs.

## Temporary USB-to-UART programming connection

Disconnect the Raspberry Pi from PA9/PA10 before making these connections.

| USB-to-UART adapter | STM32F103C8T6 |
|---|---|
| TXD, 3.3 V logic | PA10 / USART1 RX |
| RXD, 3.3 V logic | PA9 / USART1 TX |
| GND | GND |

For programming, set `BOOT0 = 1`, reset the STM32, and upload using `STM32CubeProgrammer (Serial)`. After upload, remove power, set `BOOT0 = 0`, disconnect the adapter, reconnect the Raspberry Pi UART, and reset the STM32. See `UPLOAD_STM32_USB_UART.md`.

## Alternative ST-Link programming header

| ST-Link | STM32F103C8T6 |
|---|---|
| SWDIO | PA13/SWDIO |
| SWCLK | PA14/SWCLK |
| GND | GND |
| 3.3 V reference | 3.3 V |

If the STM32 is already powered, use the ST-Link 3.3 V connection only as a voltage reference; do not power the board from two sources.

## Raspberry Pi serial configuration

On Raspberry Pi OS 64-bit, open `sudo raspi-config`, select **Interface Options > Serial Port**, disable the login shell over serial, and enable the serial hardware. Reboot, then verify that `/dev/serial0` exists.

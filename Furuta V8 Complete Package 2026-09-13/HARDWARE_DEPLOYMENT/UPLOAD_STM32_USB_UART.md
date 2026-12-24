# Upload the Furuta V8 firmware with a USB-to-UART adapter

This is the primary upload method for the current hardware because no ST-Link is available. It uses the STM32F103C8T6 factory ROM bootloader on USART1.

## Required hardware

- A USB-to-UART adapter based on CP2102, CH340, FT232, or equivalent
- Adapter UART logic configured for `3.3 V`
- Female jumper wires
- The STM32F103C8T6 board's BOOT0 jumper or BOOT0 pin

The adapter must provide 3.3 V UART logic. Do not apply 5 V logic to PA9 or PA10.

## Programming wiring

Disconnect the Raspberry Pi and keep the motor PSU off.

| USB-to-UART adapter | STM32F103C8T6 | Purpose |
|---|---|---|
| TXD | PA10 / USART1 RX | PC sends data to STM32 |
| RXD | PA9 / USART1 TX | STM32 sends data to PC |
| GND | GND | Common reference |

TX and RX must cross. Do not connect TX-to-TX.

The STM32 must also receive regulated power. Use exactly one supported power source for the board. If the adapter has a verified 3.3 V power output with enough current, it may power the board through `3.3V`. Otherwise power the STM32 board separately according to its markings and connect only UART TX, RX, and GND to the adapter. Never connect two power sources together.

## Enter the factory UART bootloader

1. Set `BOOT0 = 1` (HIGH).
2. Keep `BOOT1 = 0` if the board exposes it.
3. Press and release RESET, or power-cycle the STM32.
4. The STM32 is now waiting on USART1 at PA9/PA10.

## Arduino IDE configuration

The official Arduino serial upload method requires STM32CubeProgrammer, which must be installed separately. After it is installed, open `firmware_stm32f103c8t6/firmware_stm32f103c8t6.ino` and select:

- **Board:** `STM32 MCU based boards > Generic STM32F1 series`
- **Board part number:** `Generic F103C8Tx`
- **U(S)ART support:** `Enabled (no generic Serial)`
- **USB support:** `None`
- **Optimize:** `Smallest (-Os default)`
- **Debug symbols and core logs:** `None`
- **C Runtime Library:** `Newlib Nano (default)`
- **Upload method:** `STM32CubeProgrammer (Serial)`
- **Port:** the COM port that appears when the USB-to-UART adapter is connected

Click **Upload**. Keep BOOT0 high until the upload and verification finish.

## Start the Furuta firmware

1. Disconnect power.
2. Return `BOOT0 = 0` (LOW).
3. Remove the USB-to-UART adapter before connecting the Raspberry Pi to PA9/PA10.
4. Restore logic power and press RESET once.

If BOOT0 remains high, the board will return to the factory bootloader instead of running the Furuta firmware.

## Troubleshooting

- No COM port: install the USB-to-UART adapter's Windows driver or try a data-capable USB cable.
- Cannot connect: confirm `BOOT0 = 1`, reset after changing BOOT0, cross TX/RX, and share GND.
- Upload completes but firmware does not run: return `BOOT0 = 0` and reset.
- Serial upload still cannot connect: swap TXD and RXD once, because some adapters label the pins from the target's point of view.

The first post-upload check must use logic power only with the motor PSU off.

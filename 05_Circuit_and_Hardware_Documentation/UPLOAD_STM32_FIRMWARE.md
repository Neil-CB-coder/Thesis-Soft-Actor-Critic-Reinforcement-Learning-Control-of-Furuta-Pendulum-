# Upload the Furuta V8 firmware to STM32F103C8T6

## What you need

- STM32F103C8T6 minimum-system board
- ST-Link V2 or compatible SWD programmer
- Four female jumper wires
- USB cable for the ST-Link
- Arduino IDE on the Windows computer

The STM32 cannot normally be programmed through its USB connector until a compatible bootloader is already installed. Use ST-Link/SWD for this first upload.

## 1. Make the programming connections

Keep the motor PSU off and disconnect the Raspberry Pi while programming.

| ST-Link pin | STM32F103C8T6 pin |
|---|---|
| SWDIO | PA13 / SWDIO |
| SWCLK | PA14 / SWCLK |
| GND | GND |
| 3.3V / VTref | 3.3V |

Use only 3.3 V on the STM32's 3.3 V rail. Do not connect an ST-Link 5 V pin to it. If the STM32 is powered from another regulated source, connect the ST-Link 3.3 V/VTref only as required by that programmer and never power the board from two supplies.

Set the board's `BOOT0` jumper to `0` (LOW). Leave `BOOT1` at `0` if the board exposes it.

## 2. Open the verified sketch

Open:

`firmware_stm32f103c8t6/firmware_stm32f103c8t6.ino`

The official `STM32 MCU based boards` core version 3.0.0 is already installed on this Windows computer.

## 3. Select these Arduino IDE settings

Under **Tools**, select:

- **Board:** `STM32 MCU based boards > Generic STM32F1 series`
- **Board part number:** `Generic F103C8Tx`
- **U(S)ART support:** `Enabled (no generic Serial)`
- **USB support:** `None`
- **Optimize:** `Smallest (-Os default)`
- **Debug symbols and core logs:** `None`
- **C Runtime Library:** `Newlib Nano (default)`
- **Upload method:** `OpenOCD STLink (SWD)`

No COM port selection is required for an ST-Link/OpenOCD upload. Use `OpenOCD STLink (SWD)` because its uploader is already bundled with the installed STM32 core; STM32CubeProgrammer is not currently installed on this computer.

## 4. Upload

1. Plug the ST-Link into the computer.
2. Confirm that the motor PSU is still off.
3. Click the Arduino IDE **Upload** arrow.
4. Wait for the output panel to report that programming and verification completed.
5. Disconnect the ST-Link USB cable before changing any wiring.

The firmware starts with motor output disabled. It will not arm until it receives the expected commands and passes its pose checks.

## If the upload fails

- `unable to find a matching ST-Link`: check the ST-Link USB connection and Windows driver.
- `no device found` or `target not examined`: check SWDIO, SWCLK, GND, and the 3.3 V target reference.
- Connection fails with correct wiring: hold the STM32 RESET button, start Upload, then release RESET when OpenOCD starts connecting.
- Firmware uploads but does not start: verify `BOOT0 = 0`, then press RESET once.

Do not connect the motor PSU for the first firmware communication check. The next step after a successful upload is the logic-power, motor-off encoder and UART test.

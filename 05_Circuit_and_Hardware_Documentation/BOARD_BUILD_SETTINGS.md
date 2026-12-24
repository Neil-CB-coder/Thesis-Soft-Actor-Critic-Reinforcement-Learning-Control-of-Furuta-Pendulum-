# STM32F103C8T6 build settings

- Arduino core: `STMicroelectronics:stm32` version `3.0.0`
- Board family: `Generic STM32F1 series`
- Board part number: `Generic F103C8Tx`
- FQBN: `STMicroelectronics:stm32:GenF1:pnum=GENERIC_F103C8TX`
- Primary upload method: `STM32CubeProgrammer (Serial)` with a 3.3 V USB-to-UART adapter
- Alternative upload method: `OpenOCD STLink (SWD)` with ST-Link
- USB support: `None`
- U(S)ART support: `Enabled (no generic Serial)`
- Runtime UART: PA9 TX, PA10 RX, 115200 baud
- I2C: PB6 SCL, PB7 SDA, 400 kHz
- PWM: PA0 and PA1, 8-bit, 1 kHz

The firmware uses STM32duino's concrete `Uart` class, so the build must keep the UART module enabled without creating a generic `Serial` object (`xserial=none`).

## Verified build

Compiled successfully on 2026-09-23 with the official STM32duino 3.0.0 core and this complete FQBN:

`STMicroelectronics:stm32:GenF1:pnum=GENERIC_F103C8TX,xserial=none,usb=none,xusb=FS,opt=osstd,dbg=none,rtlib=nano,upload_method=serialMethod`

- Flash: `31,840 / 65,536 bytes` (48%)
- Static RAM: `1,580 / 20,480 bytes` (7%)
- Remaining RAM for stack and local variables: `18,900 bytes`

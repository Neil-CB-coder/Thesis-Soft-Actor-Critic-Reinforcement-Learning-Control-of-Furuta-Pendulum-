# Bill of materials: Furuta V8 Nano + Raspberry Pi 5 setup

This list covers the active breadboard prototype and the parts needed to convert it into the final soldered thesis prototype. The Raspberry Pi performs SAC inference and online learning; the Arduino Nano performs encoder acquisition, PWM, and hardware safety checks.

## Core computing and control

| Qty | Item | Required specification | Purpose |
|---:|---|---|---|
| 1 | Raspberry Pi 5 | 4 GB RAM model already available | Actor inference, replay buffer, online updates, logs |
| 1 | Raspberry Pi USB-C supply | Official 27 W, 5.1 V/5 A preferred | Stable Pi power and adequate USB current |
| 1 | Raspberry Pi storage | 64 GB or larger high-endurance microSD; USB 3 SSD optional | Raspberry Pi OS, checkpoints, replay data, logs |
| 1 | Raspberry Pi cooling | Active Cooler or suitable fan/heatsink | Sustained inference and online-learning load |
| 1 | Arduino Nano | ATmega328P, 5 V, 16 MHz | Encoders, PWM, communication, safety limits |
| 1 | Nano USB cable | Mini-B for an original Nano; match the connector on the actual board | Programming, Pi power, and Pi serial link |

## Sensors

| Qty | Item | Required specification | Purpose |
|---:|---|---|---|
| 1 | TCA9548A I2C multiplexer module | Address 0x70; compatible with 5 V bus | Separates the two identical AS5600 addresses |
| 2 | AS5600 magnetic encoder modules | I2C interface; existing validated modules | Theta and alpha position measurement |
| 2 | Diametrically magnetized encoder magnets | Match existing AS5600 mechanical geometry | Encoder shaft sensing |
| 2 | Encoder brackets/mounts | Rigid and concentric with each rotation axis | Maintains magnet alignment and air gap |
| As needed | 4.7 kOhm I2C pull-up resistors | Only if the existing modules lack usable pull-ups | SDA/SCL pull-ups |

## Motor and power stage

| Qty | Item | Required specification | Purpose |
|---:|---|---|---|
| 1 | DRV8871 motor-driver module | Existing validated carrier | Bidirectional DC motor PWM drive |
| 1 | Brushed DC motor | Existing Furuta motor | Rotating-arm actuation |
| 1 | Regulated DC motor PSU | Must match motor voltage/current and stay within DRV8871 operating limits | Motor power |
| 1 | DC-rated emergency-stop switch | Rated above the selected PSU voltage and motor current | Physically disconnects DRV8871 VM power |
| 1 | Inline fuse holder | DC rated | Protects motor-power wiring |
| 1 | Replaceable fuse | Sized from measured operating/stall current and wire rating | Overcurrent protection |
| Conditional | Bulk electrolytic capacitor | Typically 220-470 uF; voltage rating above motor PSU | Add only if the driver carrier lacks adequate bulk capacitance or hardware tests show supply dips/noise |
| Conditional | Ceramic bypass capacitor | 100 nF, placed near driver supply if the carrier lacks it | Add only if not already fitted to the driver carrier |

The DRV8871 IC operates from a motor supply of approximately 6.5-45 V. The actual PSU voltage must be selected from the motor rating, not merely from the driver's maximum rating.

MuJoCo simulation does not model the electrical supply transients these capacitors address. If the existing DRV8871 carrier already has suitable capacitors and measured hardware operation remains stable, no additional capacitor is required.

## Breadboard prototype materials

| Qty | Item | Purpose |
|---:|---|---|
| 1 | Full-size solderless breadboard | Nano, TCA9548A, and low-current logic only |
| 1 set | Male-to-male jumper wires | Breadboard signal wiring |
| 1 set | Male-to-female jumper wires | Module connections |
| As needed | 22-24 AWG stranded signal wire | Encoders and low-current control signals |
| As needed | Heavier motor wire sized for measured current | PSU, DRV8871 outputs, and motor; never through breadboard |
| Several | Screw-terminal or lever connectors | Secure motor and PSU connections |
| 1 | Digital multimeter | Continuity, voltage, polarity, and idle-bus checks |
| 1 set | Small screwdrivers, wire cutter, and wire stripper | Assembly and inspection |
| Several | Cable ties and temporary strain relief | Prevents moving mechanics from pulling wires |

## Mechanical assembly

| Qty | Item | Purpose |
|---:|---|---|
| 1 | Furuta base and motor mount | Supports motor and rotation axis |
| 1 | Rotating arm | Theta axis |
| 1 | Pendulum link | Alpha axis |
| As required | Shafts, couplers, bearings, collars, spacers, and fasteners | Low-play mechanical assembly |
| As required | Nonconductive standoffs | Mounts controllers away from metal parts |
| 1 | Guard or clear test boundary | Keeps people and loose objects out of arm travel |

## Final soldered assembly materials

Purchase or use these only after the breadboard checklist passes.

| Qty | Item | Purpose |
|---:|---|---|
| 1 | Quality perfboard or a designed PCB | Permanent low-current controller assembly |
| 2 strips | Female headers | Keeps Nano and modules removable |
| Several | Pluggable screw terminals | Encoders, driver inputs, power, and motor connections |
| As needed | Heat-shrink tubing | Insulates soldered joints |
| 1 set | Soldering iron, electronics solder, and flux | Permanent assembly |
| As needed | Ferrules or crimp terminals | Reliable stranded-wire termination |
| As needed | Cable glands or clamps | Final strain relief |
| 1 | Electronics enclosure | Protects low-voltage control electronics |

## Software and files

| Item | Purpose |
|---|---|
| Arduino IDE with Arduino AVR Boards core | Nano firmware upload |
| Raspberry Pi OS 64-bit | Pi runtime |
| Python 3, NumPy, and PySerial | Actor inference and serial control |
| PyTorch for ARM64 | Future online SAC actor/critic updates |
| `firmware_v8_sac.ino` | Active Nano firmware |
| `WIRING_NANO_RPI5.md` | Definitive pin map |
| `PROTOTYPE_TO_SOLDER_CHECKLIST.md` | Gate before permanent assembly |

## Not required for the selected Nano setup

- STM32F103C8T6 board
- ST-Link programmer
- External USB-to-UART adapter
- Raspberry Pi GPIO-to-Nano UART connection
- UART level shifter, because runtime communication uses USB
- SAC replay buffer on the Nano

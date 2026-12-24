# Offline verification, 2026-09-04

Passed:

- Python syntax and all three six-second schedules.
- Rejection of wrong pulse signs, wrong delay, shortened capture, and off-zero theta rest state.
- Calibrated angle/velocity conversion, pre-second-pulse state extraction, matched post-pulse interval, diagnostic JSON, summary CSV, and plot generation.
- MuJoCo model compilation with both joints free (`nq=2`, `nv=2`).
- Arduino CLI compilation for classic Nano, ATmega328P old bootloader: 6,766 program bytes and 613 RAM bytes.
- Local pyserial 3.5 resolves `serial.Serial` to the Windows implementation before any COM port is opened.

The source XML and calibration are copied unchanged from the original coupled-validation package. No rejected V2 friction or mesh-inertia candidate is used here.

No firmware upload, serial connection, or powered experiment was performed while preparing this package. The installed Arduino must identify as DELAY_V1 before collection is allowed. Use your existing working board/processor/port selections for upload.

`requirements-tested.txt` lists the clean runtime dependencies used for these checks. Dependencies were installed in the Codex workspace, without changing your selected VS Code interpreter.

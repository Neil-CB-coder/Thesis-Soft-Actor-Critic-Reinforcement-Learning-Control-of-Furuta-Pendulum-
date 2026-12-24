@echo off
set "IDE=C:\Program Files\Arduino IDE\Arduino IDE.exe"
set "SKETCH=%~dp0firmware_stm32f103c8t6\firmware_stm32f103c8t6.ino"

if not exist "%IDE%" (
  echo Arduino IDE was not found at:
  echo %IDE%
  pause
  exit /b 1
)

start "" "%IDE%" "%SKETCH%"

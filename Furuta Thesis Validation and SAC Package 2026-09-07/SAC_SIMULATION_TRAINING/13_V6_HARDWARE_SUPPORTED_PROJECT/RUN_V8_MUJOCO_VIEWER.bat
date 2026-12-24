@echo off
cd /d "%~dp0"
echo Loading the selected V8 policy in MuJoCo...
echo Close the MuJoCo window to stop playback.
"C:\Users\Neil Christian\Desktop\Thesis\FurutaSimulation\.venv\Scripts\python.exe" view_v8_policy.py --repeat
if errorlevel 1 (
  echo.
  echo The viewer could not start. Run this file from the project VS Code terminal.
  pause
)

@echo off
cd /d "%~dp0"
echo Loading the selected V8 policy in MuJoCo...
echo Close the MuJoCo window to stop playback.
"C:\Users\Neil Christian\Desktop\THESIS\FurutaSimulation\.venv\Scripts\python.exe" view_v8_policy.py --repeat
if errorlevel 1 (
  echo.
  echo The viewer could not start.
  echo If the error is WinError 4551, Windows Smart App Control blocked MuJoCo's native DLL.
  echo Open README.md and see the viewer troubleshooting note.
  pause
)

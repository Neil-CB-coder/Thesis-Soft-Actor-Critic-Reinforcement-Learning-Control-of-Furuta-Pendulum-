@echo off
setlocal
set "PYTHON_EXE=C:\Users\Neil Christian\Desktop\THESIS\FurutaSimulation\.venv\Scripts\python.exe"
if not exist "%PYTHON_EXE%" (
  echo Python environment not found: %PYTHON_EXE%
  pause
  exit /b 1
)
"%PYTHON_EXE%" "%~dp0hardware_controller_v8.py" --mode monitor --duration 5
pause

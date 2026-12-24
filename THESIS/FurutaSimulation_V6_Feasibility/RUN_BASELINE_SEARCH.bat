@echo off
setlocal
cd /d "%~dp0"
"C:\Users\Neil Christian\Desktop\Thesis\FurutaSimulation\.venv\Scripts\python.exe" optimize_feasibility.py --label baseline_repeat --duration 8 --segment-time 0.25 --population 96 --iterations 18
pause

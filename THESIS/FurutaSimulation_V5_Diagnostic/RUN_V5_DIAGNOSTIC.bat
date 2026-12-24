@echo off
cd /d "%~dp0"
echo Running the 120,000-step V5 acceptance-gated diagnostic...
"C:\Users\Neil Christian\Desktop\Thesis\FurutaSimulation\.venv\Scripts\python.exe" -B train_sac.py --config configs\sac_v5_diagnostic.json --output training_runs\v5_diagnostic_20260909
echo.
if errorlevel 1 (
  echo The diagnostic stopped with an error.
) else (
  echo The diagnostic completed successfully.
)
echo.
pause

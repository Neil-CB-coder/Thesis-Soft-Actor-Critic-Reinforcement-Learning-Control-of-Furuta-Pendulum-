@echo off
cd /d "%~dp0"
echo Running the 1,200-step V5 integration smoke test...
"C:\Users\Neil Christian\Desktop\Thesis\FurutaSimulation\.venv\Scripts\python.exe" -B train_sac.py --config configs\sac_v5_smoke.json --output training_runs\v5_smoke_20260909 1>v5_smoke_console.log 2>v5_smoke_errors.log
echo.
if errorlevel 1 (
  echo The smoke test failed. Error output:
  type v5_smoke_errors.log
) else (
  echo The smoke test completed successfully.
  type v5_smoke_console.log
)
echo.
pause

@echo off
cd /d "%~dp0"
echo === Exoplanet Finder: Phase 3, step WP3.3 ===
for %%F in (Data\Raw\exoTrain.csv Data\Raw\exoTest.csv) do (
  if not exist %%F echo MISSING: %%F & goto fail
)
for %%F in (Data\Raw\exoTrain.csv) do if %%~zF LSS 1000000 (
  echo Copy your real exoTrain.csv into Data\Raw, replacing the tiny placeholder.
  goto fail
)
if not exist .venv\Scripts\python.exe py -3.11 -m venv .venv
if errorlevel 1 goto fail
.venv\Scripts\python.exe -m pip install -q -r requirements.txt
if errorlevel 1 goto fail
.venv\Scripts\python.exe -m pytest -q
if errorlevel 1 goto fail
.venv\Scripts\python.exe Scripts\phase3\run_wp33.py
if errorlevel 1 goto fail
.venv\Scripts\python.exe -m pip freeze > Reports\Phase3\requirements-lock.txt
echo.
echo DONE. Copy the two tables above and send them.
pause
exit /b 0
:fail
echo.
echo STOPPED. Send a screenshot of the messages above.
pause
exit /b 1

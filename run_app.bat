@echo off
REM Installs the requirements and starts the City Hotel app (Windows).
cd /d "%~dp0"
set "PY=%LOCALAPPDATA%\Python\pythoncore-3.14-64\python.exe"
if not exist "%PY%" set "PY=py"
echo Using Python: %PY%
"%PY%" -m pip install -r requirements.txt
"%PY%" -m pip show scikit-learn | findstr /b "Version"
echo.
echo Starting the app... it opens in your browser. Close this window to stop it.
"%PY%" -m streamlit run app.py
pause

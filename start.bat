@echo off
rem Double-click to start the app. The first run installs everything and builds the index.
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe python -m venv .venv
if not exist .venv\Scripts\python.exe goto nopython
echo Checking the installed libraries...
.venv\Scripts\python -m pip install -q --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto failed
if exist data\chroma\chroma.sqlite3 goto run
if exist .env goto build
copy .env.example .env >nul
echo Fill in EDGAR_NAME and EDGAR_EMAIL in the file that opens, save it, and close it.
start /wait notepad .env
pause
:build
.venv\Scripts\python build_index.py
if errorlevel 1 goto failed
:run
.venv\Scripts\python -m streamlit run app.py
if errorlevel 1 goto failed
exit /b 0
:nopython
echo Python was not found. Install it from https://www.python.org/downloads/ and try again.
pause
exit /b 1
:failed
echo.
echo Something went wrong. The message above says what.
pause
exit /b 1

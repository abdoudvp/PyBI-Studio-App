@echo off
rem Starts PyBI Studio. Uses Anaconda when it is installed in the user folder.
cd /d "%~dp0"
set "PY=python"
if exist "%USERPROFILE%\miniconda3\python.exe" set "PY=%USERPROFILE%\miniconda3\python.exe"
if exist "%USERPROFILE%\anaconda3\python.exe" set "PY=%USERPROFILE%\anaconda3\python.exe"
if exist "%USERPROFILE%\anaconda\python.exe" set "PY=%USERPROFILE%\anaconda\python.exe"
"%PY%" -m streamlit run app.py %*
if errorlevel 1 pause

@echo off
rem Chat with the agent (version v3).
rem Key: GIGACHAT_CREDENTIALS env variable, otherwise the first line of secret.txt two folders above.
rem Certificates: GIGACHAT_CA_BUNDLE_FILE env variable (Russian Trusted Root CA + Sub CA, see README).
cd /d "%~dp0"
if not defined GIGACHAT_CREDENTIALS if exist "%~dp0..\..\secret.txt" set /p GIGACHAT_CREDENTIALS=<"%~dp0..\..\secret.txt"
if not defined GIGACHAT_CA_BUNDLE_FILE if exist "%LOCALAPPDATA%\Temp\lr7\certs\bundle.pem" set "GIGACHAT_CA_BUNDLE_FILE=%LOCALAPPDATA%\Temp\lr7\certs\bundle.pem"
set "PY=python"
if exist "%LOCALAPPDATA%\Temp\proj\venv\Scripts\python.exe" set "PY=%LOCALAPPDATA%\Temp\proj\venv\Scripts\python.exe"
if not defined GIGACHAT_CREDENTIALS (echo Set GIGACHAT_CREDENTIALS - see README & pause & exit /b 1)
"%PY%" -W ignore scripts\chat.py
pause

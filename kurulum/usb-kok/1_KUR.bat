@echo off
REM ==========================================================================
REM  Yapay Zeka Aynasi - Kurulum (tek seferlik)
REM  Cift tiklayin. Yonetici izni sorulunca EVET deyin.
REM ==========================================================================
setlocal
cd /d "%~dp0"
set "SCRIPT=%~dp0uygulama\kurulum\install.ps1"
if not exist "%SCRIPT%" set "SCRIPT=%~dp0..\install.ps1"

net session >nul 2>&1
if %errorlevel% neq 0 (
    echo Yonetici izni isteniyor...
    powershell -NoProfile -ExecutionPolicy Bypass -Command "Start-Process -FilePath '%~f0' -Verb RunAs"
    exit /b
)

powershell -NoProfile -ExecutionPolicy Bypass -File "%SCRIPT%"
echo.
pause

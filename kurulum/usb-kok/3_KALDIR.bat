@echo off
REM ==========================================================================
REM  Yapay Zeka Aynasi - Kaldirma (bekci gorevi, otomatik oturum, Chrome kiosk ayarlari)
REM ==========================================================================
setlocal
cd /d "%~dp0"
set "SCRIPT=%~dp0uygulama\kurulum\uninstall.ps1"
if not exist "%SCRIPT%" set "SCRIPT=%~dp0..\uninstall.ps1"

net session >nul 2>&1
if %errorlevel% neq 0 (
    echo Yonetici izni isteniyor...
    powershell -NoProfile -ExecutionPolicy Bypass -Command "Start-Process -FilePath '%~f0' -Verb RunAs"
    exit /b
)

powershell -NoProfile -ExecutionPolicy Bypass -File "%SCRIPT%"

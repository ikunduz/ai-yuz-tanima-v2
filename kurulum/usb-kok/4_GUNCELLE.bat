@echo off
REM ==========================================================================
REM  Yapay Zeka Aynasi - Guncelleme
REM  USB'deki yeni uygulama dosyalarini kopyalar, paketleri tamamlar, sergiyi
REM  yeniden baslatir. Bu bilgisayardaki config\deney.json ve sayaclar korunur.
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

powershell -NoProfile -ExecutionPolicy Bypass -File "%SCRIPT%" -Update
echo.
pause

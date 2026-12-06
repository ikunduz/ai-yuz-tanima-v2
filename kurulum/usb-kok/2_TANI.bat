@echo off
REM ==========================================================================
REM  Yapay Zeka Aynasi - Tani (hicbir ayari degistirmez)
REM  Sonuc ekranda gorunur ve USB'deki "rapor" klasorune kaydedilir.
REM ==========================================================================
setlocal
cd /d "%~dp0"
set "SCRIPT=%~dp0uygulama\kurulum\tani.ps1"
if not exist "%SCRIPT%" set "SCRIPT=%~dp0..\tani.ps1"
powershell -NoProfile -ExecutionPolicy Bypass -File "%SCRIPT%"
echo.
pause

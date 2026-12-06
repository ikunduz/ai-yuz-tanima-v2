# ============================================================================
# Yapay Zeka Aynasi - ortak ayarlar
# Diger tum kurulum scriptleri bu dosyayi okur. Klasor ya da port degisirse yalnizca burayi duzelt.
# (Bu dosyalarda bilerek Turkce harf yok: Windows PowerShell 5.1 kodlama sorunu cikarmasin.)
# ============================================================================

$InstallRoot  = 'C:\YapayZekaAynasi'
$AppDir       = Join-Path $InstallRoot 'uygulama'
$KioskDir     = Join-Path $AppDir 'kurulum'      # bekci, dongu ve baslatici buradan calisir
$ProfileDir   = Join-Path $InstallRoot 'chrome-profil'
$LogDir       = Join-Path $InstallRoot 'log'

$Python       = Join-Path $AppDir '.venv\Scripts\python.exe'
$ServerPort   = 8765
$KioskUrl     = "http://127.0.0.1:$ServerPort/"
$HealthUrl    = "http://127.0.0.1:$ServerPort/health"

# Uygulama Ctrl+Shift+Q (iki kez) ile bakim moduna gecince bu dosyayi yazar.
# Dosya varken bekci hicbir seyi yeniden baslatmaz. Bilgisayar yeniden baslayinca bakim biter.
$MaintenanceFlag = Join-Path $AppDir 'data\BAKIM'

$TaskName     = 'Yapay Zeka Aynasi Bekci'

# Python surumu: mediapipe, torch (CUDA) ve numpy 1.26 ile uyumlu olan
$PythonVersion    = '3.11'
$PythonInstallUrl = 'https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe'

# RTX 4060 icin CUDA'li torch
$TorchIndexUrl = 'https://download.pytorch.org/whl/cu128'
$TorchPackages = @('torch==2.8.0', 'torchvision==0.23.0')

# Chrome pencere basligi bu ifadeyi icerirse sayfa "saglikli" sayilir (harfe duyarli).
# Uygulamanin basligi "Yapay Zeka Aynasi" (a sapkali), baslatici sayfasininki de ayni ile baslar.
$HealthyTitlePattern = 'Yapay Zek'

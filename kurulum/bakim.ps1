# ============================================================================
# Yapay Zeka Aynasi - Bakim modu
# ----------------------------------------------------------------------------
# Uygulamada Ctrl+Shift+Q iki kez basilinca sunucu data\BAKIM dosyasini yazar
# ve bu scripti calistirir. Kiosk Chrome'u kapanir, Python sunucusu kendisi
# kapanir; bekci isaret durdukca hicbir seyi yeniden baslatmaz.
# Sergiye donmek: masaustundeki "Yapay Zeka Aynasi - Baslat" kisayolu
# ya da bilgisayari yeniden baslatmak.
# ============================================================================

$ErrorActionPreference = 'Continue'
. (Join-Path $PSScriptRoot 'ayarlar.ps1')

try {
    if (-not (Test-Path $LogDir)) { New-Item -ItemType Directory -Path $LogDir -Force | Out-Null }
    Add-Content -Path (Join-Path $LogDir 'bekci.log') -Value ('[{0}] [INFO] Bakim modu: kiosk Chrome kapatiliyor.' -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss')) -Encoding UTF8
} catch { }

Start-Sleep -Seconds 1
$needle = $ProfileDir.ToLower()
Get-CimInstance -ClassName Win32_Process -Filter "Name = 'chrome.exe'" -ErrorAction SilentlyContinue |
    Where-Object { $_.CommandLine -and $_.CommandLine.ToLower().Contains($needle) } |
    ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }

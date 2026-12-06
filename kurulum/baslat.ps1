# ============================================================================
# Yapay Zeka Aynasi - Sergiyi baslat (bakim modundan cikis)
# Masaustundeki "Yapay Zeka Aynasi - Baslat" kisayolu bunu calistirir.
# ============================================================================

$ErrorActionPreference = 'Continue'
. (Join-Path $PSScriptRoot 'ayarlar.ps1')

if (Test-Path $MaintenanceFlag) { Remove-Item $MaintenanceFlag -Force -ErrorAction SilentlyContinue }
& (Join-Path $PSScriptRoot 'bekci.ps1')

# ============================================================================
# Yapay Zeka Aynasi - sunucu dongusu
# ----------------------------------------------------------------------------
# Bekci bunu kiosk kullanicisinin oturumunda, pencere acmadan baslatir.
# Python algi sunucusunu calistirir; kapanirsa (cokme, kendi bekcisi, guncelleme)
# birkac saniye icinde yeniden baslatir. Bakim isareti varken durur.
# Ust uste hizli cokmelerde bekleme suresi 60 saniyeye kadar uzar.
# ============================================================================

$ErrorActionPreference = 'Continue'
. (Join-Path $PSScriptRoot 'ayarlar.ps1')

$LogFile = Join-Path $LogDir 'sunucu-dongu.log'

function Write-Log {
    param([string]$Message, [string]$Level = 'INFO')
    try {
        if (-not (Test-Path $LogDir)) { New-Item -ItemType Directory -Path $LogDir -Force | Out-Null }
        if ((Test-Path $LogFile) -and ((Get-Item $LogFile).Length -gt 1MB)) {
            Move-Item -Path $LogFile -Destination (Join-Path $LogDir 'sunucu-dongu.eski.log') -Force
        }
        Add-Content -Path $LogFile -Value ('[{0}] [{1}] {2}' -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $Level, $Message) -Encoding UTF8
    } catch { }
}

# Ayni anda tek dongu calissin
$created = $false
$mutex = [System.Threading.Mutex]::new($true, 'Local\YapayZekaAynasiSunucuDongu', [ref]$created)
if (-not $created) { $mutex.Dispose(); exit 0 }

if (-not (Test-Path $Python)) {
    Write-Log "Python bulunamadi: $Python  (kurulumu tekrar calistirin)" 'ERROR'
    exit 1
}

# Modeller yerelde; internete gitmeye calisip acilisi geciktirmesin
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:HF_HUB_DISABLE_TELEMETRY = '1'
$env:PYTHONUTF8 = '1'

$logsDir = Join-Path $AppDir 'logs'
if (-not (Test-Path $logsDir)) { New-Item -ItemType Directory -Path $logsDir -Force | Out-Null }

$delay = 3
Write-Log 'Sunucu dongusu basladi.'
try {
    while ($true) {
        if (Test-Path $MaintenanceFlag) { Write-Log 'Bakim isareti var; dongu duruyor.'; break }

        $started = Get-Date
        try {
            $proc = Start-Process -FilePath $Python -ArgumentList @('-m', 'src.server') -WorkingDirectory $AppDir `
                -NoNewWindow -PassThru `
                -RedirectStandardOutput (Join-Path $logsDir 'son-cikti.txt') `
                -RedirectStandardError (Join-Path $logsDir 'son-hata.txt')
            Write-Log "Sunucu baslatildi (PID $($proc.Id))."
            $proc.WaitForExit()
            $code = $proc.ExitCode
        } catch {
            $code = -1
            Write-Log "Sunucu baslatilamadi: $($_.Exception.Message)" 'ERROR'
        }

        $ran = ((Get-Date) - $started).TotalSeconds
        if (Test-Path $MaintenanceFlag) { Write-Log 'Sunucu bakim icin kapandi.'; break }
        Write-Log ("Sunucu kapandi (cikis kodu {0}, {1:N0} sn calisti)." -f $code, $ran) 'WARN'

        # Hemen cokuyorsa (ornegin bozuk ayar) bilgisayari yormadan aralari uzat
        if ($ran -lt 60) { $delay = [Math]::Min($delay * 2, 60) } else { $delay = 3 }
        Start-Sleep -Seconds $delay
    }
} finally {
    $mutex.ReleaseMutex()
    $mutex.Dispose()
}

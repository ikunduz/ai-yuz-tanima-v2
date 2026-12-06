# ============================================================================
# Yapay Zeka Aynasi - Bekci (watchdog)
# ----------------------------------------------------------------------------
# Kiosk kullanicisinin KENDI oturumunda, zamanlanmis gorevle her dakika calisir.
# (Kamera ve ekran ancak kullanicinin oturumunda kullanilabilir; SYSTEM hesabinin
#  actigi pencere ekranda gorunmez.)
#
# Her calismada:
#   0. Bakim isareti varsa hicbir sey yapmaz. Isaret son acilistan eskiyse siler
#      (bilgisayari yeniden baslatmak bakimi bitirir).
#   1. Sunucu dongusu calismiyorsa baslatir (o da Python sunucusunu acik tutar).
#   2. Sunucu 2 dakikadan uzun suredir aciksa /health adresine sorar. 3 dakika
#      ust uste cevap yoksa Python'u kapatir; dongu birkac saniyede yeniden acar.
#   3. Kiosk Chrome'u calismiyorsa baslatir. Pencere basliginda uygulama yoksa
#      (ornegin hata sayfasinda takildiysa) 3 dakika sonra Chrome'u yeniden baslatir.
#   4. Sabah 05:00-07:00 arasinda, 20 saatten uzun acik kalan Chrome'u ve
#      Python'u tazeler (bellek birikmesin).
#   5. Ekran koruyucu, bildirimler kapali; kamera izni acik kalir.
# ============================================================================

$ErrorActionPreference = 'Continue'
. (Join-Path $PSScriptRoot 'ayarlar.ps1')

$LogFile    = Join-Path $LogDir 'bekci.log'
$StateFile  = Join-Path $LogDir 'bekci-durum.json'
$MaxStrikes = 3

function Write-Log {
    param([string]$Message, [string]$Level = 'INFO')
    try {
        if (-not (Test-Path $LogDir)) { New-Item -ItemType Directory -Path $LogDir -Force | Out-Null }
        if ((Test-Path $LogFile) -and ((Get-Item $LogFile).Length -gt 2MB)) {
            Move-Item -Path $LogFile -Destination (Join-Path $LogDir 'bekci.eski.log') -Force
        }
        Add-Content -Path $LogFile -Value ('[{0}] [{1}] {2}' -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $Level, $Message) -Encoding UTF8
    } catch { }
}

function Read-State {
    $state = @{ chrome = 0; server = 0 }
    try {
        if (Test-Path $StateFile) {
            $data = Get-Content -Path $StateFile -Raw | ConvertFrom-Json
            if ($data.chrome) { $state.chrome = [int]$data.chrome }
            if ($data.server) { $state.server = [int]$data.server }
        }
    } catch { }
    return $state
}

function Save-State {
    param($State)
    try { ($State | ConvertTo-Json -Compress) | Set-Content -Path $StateFile -Encoding ASCII } catch { }
}

function Get-Processes {
    param([string]$Name, [string]$Needle)
    try {
        $all = Get-CimInstance -ClassName Win32_Process -Filter "Name = '$Name'" -ErrorAction Stop
    } catch {
        $all = Get-WmiObject -Class Win32_Process -Filter "Name = '$Name'"
    }
    $needleLower = $Needle.ToLower()
    return @($all | Where-Object { $_.CommandLine -and $_.CommandLine.ToLower().Contains($needleLower) })
}

function Get-ProcessAgeHours {
    param($CimProcess)
    try { return ((Get-Date) - (Get-Process -Id $CimProcess.ProcessId -ErrorAction Stop).StartTime).TotalHours } catch { return 0 }
}

function Get-LoopProcesses   { return Get-Processes -Name 'powershell.exe' -Needle 'sunucu-dongu.ps1' }
# The venv python.exe is only a launcher; the real interpreter (in Program Files) is its child.
# Both carry "-m src.server" on the command line, so match on that.
function Get-ServerProcesses { return Get-Processes -Name 'python.exe' -Needle '-m src.server' }
function Get-ChromeProcesses { return Get-Processes -Name 'chrome.exe' -Needle $ProfileDir }

function Get-ChromePath {
    foreach ($path in @(
        (Join-Path $env:ProgramFiles 'Google\Chrome\Application\chrome.exe'),
        (Join-Path ${env:ProgramFiles(x86)} 'Google\Chrome\Application\chrome.exe'),
        (Join-Path $env:LOCALAPPDATA 'Google\Chrome\Application\chrome.exe'))) {
        if ($path -and (Test-Path $path)) { return $path }
    }
    return $null
}

function Reset-ChromeCrashFlag {
    # Chrome beklenmedik kapanista "sayfalari geri yukle" balonu gosterir; bunu engelle
    $pref = Join-Path $ProfileDir 'Default\Preferences'
    if (-not (Test-Path $pref)) { return }
    try {
        $text = [IO.File]::ReadAllText($pref)
        $fixed = $text -replace '"exit_type"\s*:\s*"[A-Za-z]+"', '"exit_type":"Normal"'
        $fixed = $fixed -replace '"exited_cleanly"\s*:\s*false', '"exited_cleanly":true'
        if ($fixed -ne $text) { [IO.File]::WriteAllText($pref, $fixed, (New-Object System.Text.UTF8Encoding $false)) }
    } catch { Write-Log "Chrome tercih dosyasi duzeltilemedi: $($_.Exception.Message)" 'WARN' }
}

function Stop-KioskChrome {
    foreach ($p in (Get-ChromeProcesses)) { try { Stop-Process -Id $p.ProcessId -Force -ErrorAction Stop } catch { } }
    Start-Sleep -Seconds 3
}

function Start-KioskChrome {
    $chrome = Get-ChromePath
    if (-not $chrome) { Write-Log 'Chrome bulunamadi! 1_KUR.bat ile kurulumu tekrar calistirin.' 'ERROR'; return }
    if (-not (Test-Path $ProfileDir)) { New-Item -ItemType Directory -Path $ProfileDir -Force | Out-Null }
    Reset-ChromeCrashFlag
    $launcher = 'file:///' + ((Join-Path $KioskDir 'baslatici.html') -replace '\\', '/')
    $chromeArgs = @(
        '--kiosk', $launcher,
        "--user-data-dir=`"$ProfileDir`"",
        '--no-first-run', '--no-default-browser-check',
        '--disable-features=Translate,TranslateUI,MediaRouter,CalculateNativeWinOcclusion',
        '--noerrdialogs', '--disable-session-crashed-bubble', '--disable-infobars',
        '--overscroll-history-navigation=0', '--disable-pinch',
        '--autoplay-policy=no-user-gesture-required',
        # Pencere arkada sanilsa bile animasyonlar yavaslamasin
        '--disable-background-timer-throttling', '--disable-renderer-backgrounding', '--disable-backgrounding-occluded-windows',
        '--password-store=basic'
    )
    Start-Process -FilePath $chrome -ArgumentList $chromeArgs
    Write-Log "Chrome kiosk baslatildi."
}

function Start-ServerLoop {
    $vbs = Join-Path $KioskDir 'gizli-calistir.vbs'
    $loop = Join-Path $KioskDir 'sunucu-dongu.ps1'
    Start-Process -FilePath 'wscript.exe' -ArgumentList @('//B', '//Nologo', "`"$vbs`"", "`"$loop`"", '1') -WorkingDirectory $KioskDir
    Write-Log 'Sunucu dongusu baslatildi.'
}

function Test-ServerHealth {
    # Kurum proxy'si ayarli olsa bile dogrudan 127.0.0.1'e sor
    try {
        $req = [System.Net.HttpWebRequest]::Create($HealthUrl)
        $req.Proxy = $null
        $req.Timeout = 6000
        $req.ReadWriteTimeout = 6000
        $resp = $req.GetResponse()
        $code = [int]$resp.StatusCode
        $resp.Close()
        return ($code -eq 200)
    } catch {
        return $false
    }
}

function Set-UserKioskComfort {
    # Ekran koruyucu ve Windows bildirim balonlari kapali kalsin
    try { Set-ItemProperty -Path 'HKCU:\Control Panel\Desktop' -Name 'ScreenSaveActive' -Value '0' -ErrorAction Stop } catch { }
    foreach ($item in @(
        @('HKCU:\Software\Microsoft\Windows\CurrentVersion\PushNotifications', 'ToastEnabled', 0),
        @('HKCU:\Software\Microsoft\Windows\CurrentVersion\UserProfileEngagement', 'ScoobeSystemSettingEnabled', 0),
        @('HKCU:\Software\Microsoft\Windows\CurrentVersion\ContentDeliveryManager', 'SubscribedContent-310093Enabled', 0))) {
        try {
            if (-not (Test-Path $item[0])) { New-Item -Path $item[0] -Force | Out-Null }
            Set-ItemProperty -Path $item[0] -Name $item[1] -Value $item[2] -Type DWord -ErrorAction Stop
        } catch { }
    }
    # Masaustu uygulamalarinin kameraya erisimi (Ayarlar > Gizlilik > Kamera)
    try {
        $cam = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\CapabilityAccessManager\ConsentStore\webcam'
        if (-not (Test-Path $cam)) { New-Item -Path $cam -Force | Out-Null }
        Set-ItemProperty -Path $cam -Name 'Value' -Value 'Allow' -ErrorAction Stop
        $np = Join-Path $cam 'NonPackaged'
        if (-not (Test-Path $np)) { New-Item -Path $np -Force | Out-Null }
        Set-ItemProperty -Path $np -Name 'Value' -Value 'Allow' -ErrorAction Stop
    } catch { }
}

# ---------------------------------------------------------------------------
# Ana akis
# ---------------------------------------------------------------------------

Set-UserKioskComfort

# 0. Bakim
if (Test-Path $MaintenanceFlag) {
    try {
        $boot = (Get-CimInstance -ClassName Win32_OperatingSystem -ErrorAction Stop).LastBootUpTime
        if ((Get-Item $MaintenanceFlag).LastWriteTime -lt $boot) {
            Remove-Item $MaintenanceFlag -Force
            Write-Log 'Bakim modu bilgisayarin yeniden baslamasiyla bitti; sergi aciliyor.'
        } else {
            exit 0
        }
    } catch {
        exit 0
    }
}

$state = Read-State

# 1. Sunucu dongusu
$loops = Get-LoopProcesses
if ($loops.Count -eq 0) {
    Write-Log 'Sunucu dongusu calismiyor, baslatiliyor.' 'WARN'
    Start-ServerLoop
    $state.server = 0
} else {
    # 2. Sunucu sagligi (acilista modellerin yuklenmesine zaman tani)
    $servers = Get-ServerProcesses
    $oldEnough = @($servers | Where-Object { (Get-ProcessAgeHours $_) * 60 -ge 2 }).Count -gt 0
    if ($oldEnough) {
        if (Test-ServerHealth) {
            if ($state.server -ne 0) { Write-Log 'Sunucu tekrar saglikli.' }
            $state.server = 0
        } else {
            $state.server += 1
            Write-Log "Sunucu /health cevap vermiyor [$($state.server)/$MaxStrikes]" 'WARN'
            if ($state.server -ge $MaxStrikes) {
                Write-Log 'Python sunucusu kapatiliyor; dongu yeniden baslatacak.' 'WARN'
                foreach ($p in $servers) { try { Stop-Process -Id $p.ProcessId -Force -ErrorAction Stop } catch { } }
                $state.server = 0
            }
        }
    }
}

# 3. Chrome
$chromeProcs = Get-ChromeProcesses
if ($chromeProcs.Count -eq 0) {
    Write-Log 'Kiosk Chrome calismiyor, baslatiliyor.'
    Start-KioskChrome
    $state.chrome = 0
} else {
    $titles = @()
    foreach ($p in $chromeProcs) {
        try { $t = (Get-Process -Id $p.ProcessId -ErrorAction Stop).MainWindowTitle; if ($t) { $titles += $t } } catch { }
    }
    $healthy = @($titles | Where-Object { $_ -cmatch $HealthyTitlePattern }).Count -gt 0
    if ($healthy) {
        if ($state.chrome -ne 0) { Write-Log 'Uygulama sayfasi tekrar gorunuyor.' }
        $state.chrome = 0
    } else {
        $state.chrome += 1
        $shown = if ($titles.Count -gt 0) { $titles -join ' | ' } else { '(baslik yok)' }
        Write-Log "Uygulama sayfasi gorunmuyor. Pencere: $shown [$($state.chrome)/$MaxStrikes]" 'WARN'
        if ($state.chrome -ge $MaxStrikes) {
            Write-Log 'Chrome yeniden baslatiliyor.' 'WARN'
            Stop-KioskChrome
            Start-KioskChrome
            $state.chrome = 0
        }
    }

    # 4. Gunluk tazeleme
    $hour = (Get-Date).Hour
    if ($healthy -and $hour -ge 5 -and $hour -lt 7) {
        $oldestChrome = ($chromeProcs | ForEach-Object { Get-ProcessAgeHours $_ } | Measure-Object -Maximum).Maximum
        if ($oldestChrome -ge 20) {
            Write-Log 'Gunluk tazeleme: Chrome yeniden baslatiliyor.'
            Stop-KioskChrome
            Start-KioskChrome
        }
        foreach ($p in (Get-ServerProcesses)) {
            if ((Get-ProcessAgeHours $p) -ge 20) {
                Write-Log 'Gunluk tazeleme: Python sunucusu yeniden baslatiliyor.'
                try { Stop-Process -Id $p.ProcessId -Force -ErrorAction Stop } catch { }
            }
        }
    }
}

Save-State $state
exit 0

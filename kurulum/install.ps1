# ============================================================================
# Yapay Zeka Aynasi - Windows kurulumu (HP + RTX 4060 + LG OLED)
# ----------------------------------------------------------------------------
# 1_KUR.bat bunu yonetici olarak calistirir. 4_GUNCELLE.bat ayni scripti
# -Update ile calistirir: yalnizca uygulama dosyalari ve Python paketleri yenilenir.
#
# Tam kurulum adimlari:
#   1. Tani (etki alani / grup ilkesi engelleri dahil)
#   2. Kiosk hesabi (otomatik oturum acacak Windows hesabi)
#   3. Uygulama dosyalari  -> C:\YapayZekaAynasi\uygulama
#   4. Python 3.11 (tum kullanicilar icin)
#   5. Python ortami, CUDA'li torch ve paketler
#   6. Google Chrome ve kiosk ayarlari
#   7. Bekci gorevi ve masaustu kisayolu
#   8. Otomatik oturum acma
#   9. Guc, acilis, guncelleme ve kamera izni ayarlari
#  10. Uzak masaustu (RustDesk)
# Tekrar calistirmak zararsizdir; yapilmis adimlar atlanir ya da guncellenir.
# ============================================================================

param([switch]$Update)

$ErrorActionPreference = 'Continue'
$Here = $PSScriptRoot
$SourceApp = Split-Path -Parent $Here
$UsbRoot = Split-Path -Parent $SourceApp

. (Join-Path $Here 'ayarlar.ps1')
. (Join-Path $Here 'tani.ps1')

function Write-Step { param([string]$Text) Write-Host ''; Write-Host "==> $Text" -ForegroundColor Cyan }
function Write-Ok   { param([string]$Text) Write-Host "    [OK] $Text" -ForegroundColor Green }
function Write-Warn { param([string]$Text) Write-Host "    [!]  $Text" -ForegroundColor Yellow }
function Write-Err  { param([string]$Text) Write-Host "    [X]  $Text" -ForegroundColor Red }

function Invoke-Quiet {
    # Harici komutu (schtasks, bcdedit...) sessizce calistirir, cikis kodunu dondurur.
    param([string]$FilePath, [string[]]$Arguments)
    try {
        $p = Start-Process -FilePath $FilePath -ArgumentList $Arguments -NoNewWindow -Wait -PassThru `
            -RedirectStandardOutput (Join-Path $env:TEMP 'ayna-out.txt') -RedirectStandardError (Join-Path $env:TEMP 'ayna-err.txt')
        return $p.ExitCode
    } catch {
        return -1
    }
}

function Read-YesNo {
    param([string]$Question)
    while ($true) {
        $answer = (Read-Host "$Question (E/H)").Trim().ToUpper()
        if ($answer -eq 'E' -or $answer -eq 'EVET' -or $answer -eq 'Y') { return $true }
        if ($answer -eq 'H' -or $answer -eq 'HAYIR' -or $answer -eq 'N') { return $false }
    }
}

function Set-RegValue {
    param([string]$Path, [string]$Name, $Value, [string]$Type = 'DWord')
    if (-not (Test-Path $Path)) { New-Item -Path $Path -Force | Out-Null }
    New-ItemProperty -Path $Path -Name $Name -Value $Value -PropertyType $Type -Force | Out-Null
}

function Stop-Exhibit {
    # Guncelleme sirasinda dosyalar kilitli kalmasin: bakim isaretini koy, Python'u ve kiosk Chrome'unu kapat.
    $dataDir = Split-Path -Parent $MaintenanceFlag
    if (-not (Test-Path $dataDir)) { New-Item -ItemType Directory -Path $dataDir -Force | Out-Null }
    Set-Content -Path $MaintenanceFlag -Value ('guncelleme ' + (Get-Date -Format 'yyyy-MM-dd HH:mm:ss')) -Encoding ASCII
    Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -and $_.CommandLine.Contains('-m src.server') } |
        ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
    Get-CimInstance Win32_Process -Filter "Name = 'chrome.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -and $_.CommandLine.ToLower().Contains($ProfileDir.ToLower()) } |
        ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
    Start-Sleep -Seconds 4
}

function Start-Exhibit {
    if (Test-Path $MaintenanceFlag) { Remove-Item $MaintenanceFlag -Force -ErrorAction SilentlyContinue }
    $code = Invoke-Quiet 'schtasks.exe' @('/Run', '/TN', "`"$TaskName`"")
    if ($code -eq 0) { Write-Ok 'Sergi yeniden baslatiliyor (bekci calistirildi).' }
    else { Write-Warn 'Bekci simdi calistirilamadi; kiosk hesabi oturum acinca kendiliginden baslar.' }
}

# ---------------------------------------------------------------------------
# 0. Hazirlik
# ---------------------------------------------------------------------------

$isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
    [Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $isAdmin) {
    Write-Err 'Bu kurulum yonetici olarak calismali. 1_KUR.bat dosyasina cift tiklayin ve izin isteginde EVET deyin.'
    Read-Host 'Kapatmak icin Enter'
    exit 1
}

$ReportDir = Join-Path $UsbRoot 'rapor'
try {
    if (-not (Test-Path $ReportDir)) { New-Item -ItemType Directory -Path $ReportDir -Force | Out-Null }
    $probe = Join-Path $ReportDir '.yazma-testi'
    Set-Content -Path $probe -Value 'ok'
    Remove-Item $probe -Force
} catch {
    $ReportDir = $LogDir
    if (-not (Test-Path $ReportDir)) { New-Item -ItemType Directory -Path $ReportDir -Force | Out-Null }
}
$mode = if ($Update) { 'guncelleme' } else { 'kurulum' }
try { Start-Transcript -Path (Join-Path $ReportDir ("{0}-{1}-{2}.txt" -f $mode, $env:COMPUTERNAME, (Get-Date -Format 'yyyyMMdd-HHmmss'))) | Out-Null } catch { }

Clear-Host
Write-Host '=================================================================' -ForegroundColor Cyan
if ($Update) {
    Write-Host '   Yapay Zeka Aynasi - Guncelleme' -ForegroundColor Cyan
} else {
    Write-Host '   Yapay Zeka Aynasi - Kurulum' -ForegroundColor Cyan
}
Write-Host '=================================================================' -ForegroundColor Cyan
Write-Host "   Kaynak : $SourceApp"
Write-Host "   Hedef  : $AppDir"
if (-not $Update) { Write-Host '   Ilk kurulum internet hizina gore 15-40 dakika surer (CUDA paketleri ~3 GB).' }

if (-not (Test-Path (Join-Path $SourceApp 'src\server.py'))) {
    Write-Err "Uygulama dosyalari bulunamadi: $SourceApp"
    Write-Host '    Bu script USB''deki "uygulama\kurulum" klasorunden calismali (1_KUR.bat).'
    Read-Host 'Kapatmak icin Enter'
    exit 1
}

$step = 0
$total = if ($Update) { 3 } else { 10 }
function Next-Step { param([string]$Text) $script:step++; Write-Step ("{0}/{1}  {2}" -f $script:step, $total, $Text) }

$kioskUser = $null
if ($Update) {
    $kioskUser = (Get-ItemProperty 'HKLM:\SOFTWARE\Microsoft\Windows NT\CurrentVersion\Winlogon' -ErrorAction SilentlyContinue).DefaultUserName
    Write-Host ''
    Write-Host '    Sergi guncelleme icin durduruluyor...'
    Stop-Exhibit
}

# ---------------------------------------------------------------------------
# 1. Tani
# ---------------------------------------------------------------------------

if (-not $Update) {
    Next-Step 'Bilgisayar ve grup ilkesi tanisi'
    $null = Invoke-AynaDiagnostics -ReportDir $ReportDir -Short
    Write-Host ''
    Write-Host '    [X] satiri varsa kurulum yine calisir, ama o engel kalkmadan sergi kendi kendine acilmayabilir.' -ForegroundColor Gray
    Write-Host '    Etki alanindaki bilgisayarlar icin bilgi islemden istenecekler OKU_BENI.txt icinde.' -ForegroundColor Gray
    Write-Host 'Devam etmek icin Enter...' -ForegroundColor Gray
    $null = Read-Host
}

# ---------------------------------------------------------------------------
# 2. Kiosk hesabi
# ---------------------------------------------------------------------------

function Test-LocalAccount {
    param([string]$Name)
    try { $null = Get-LocalUser -Name $Name -ErrorAction Stop; return $true }
    catch { return ((Invoke-Quiet 'net.exe' @('user', "`"$Name`"")) -eq 0) }
}

function Test-IsLocalAdmin {
    param([string]$Name)
    try {
        $members = @(Get-LocalGroupMember -SID 'S-1-5-32-544' -ErrorAction Stop | ForEach-Object { ($_.Name -split '\\')[-1] })
        return ($members -contains $Name)
    } catch { return $false }
}

$kioskPassword = ''
if (-not $Update) {
    Next-Step 'Kiosk hesabi'
    $wl = Get-ItemProperty 'HKLM:\SOFTWARE\Microsoft\Windows NT\CurrentVersion\Winlogon' -ErrorAction SilentlyContinue
    $defaultUser = if ($wl.AutoAdminLogon -eq '1' -and $wl.DefaultUserName) { $wl.DefaultUserName } else { 'sergi' }
    Write-Host '    Bilgisayar acilinca hangi YEREL Windows hesabiyla oturum acilsin ve sergi gosterilsin?'
    Write-Host '    Etki alani (belediye) hesabi degil, bu bilgisayardaki yerel bir hesap olmali.'
    Write-Host "    (Enter = koseli parantezdeki. Yoksa olusturmayi teklif ederim.)"
    $kioskUser = Read-Host "    Hesap adi [$defaultUser]"
    if ([string]::IsNullOrWhiteSpace($kioskUser)) { $kioskUser = $defaultUser }
    $kioskUser = $kioskUser.Trim()

    if (-not (Test-LocalAccount $kioskUser)) {
        Write-Warn "'$kioskUser' adinda yerel hesap yok."
        if (Read-YesNo "    '$kioskUser' adinda sifresiz, standart (yonetici olmayan) bir hesap olusturulsun mu?") {
            $code = Invoke-Quiet 'net.exe' @('user', "`"$kioskUser`"", '/add', '/passwordreq:no', '/active:yes')
            if ($code -eq 0) {
                try { Set-LocalUser -Name $kioskUser -PasswordNeverExpires $true -ErrorAction Stop } catch { }
                Write-Ok "Hesap olusturuldu: $kioskUser"
            } else {
                Write-Err 'Hesap olusturulamadi (etki alani ilkesi engelliyor olabilir). Kurulum durduruldu.'
                Read-Host 'Kapatmak icin Enter'
                exit 1
            }
        } else {
            Write-Err 'Gecerli bir yerel hesap gerekli. Kurulum durduruldu.'
            Read-Host 'Kapatmak icin Enter'
            exit 1
        }
    }
    if (Test-IsLocalAdmin $kioskUser) {
        Write-Warn "'$kioskUser' bir YONETICI hesabi. Calisir; ama ziyaretcilere acik ekranda standart hesap daha guvenlidir."
    }

    Add-Type -AssemblyName System.DirectoryServices.AccountManagement -ErrorAction SilentlyContinue
    for ($try = 1; $try -le 3; $try++) {
        $secure = Read-Host "    '$kioskUser' hesabinin sifresi (sifre yoksa bos birakip Enter)" -AsSecureString
        $bstr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure)
        try { $kioskPassword = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($bstr) }
        finally { [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bstr) }
        if ($kioskPassword -eq '') { break }
        $valid = $true
        try {
            $ctx = New-Object System.DirectoryServices.AccountManagement.PrincipalContext('Machine', $env:COMPUTERNAME)
            $valid = $ctx.ValidateCredentials($kioskUser, $kioskPassword)
        } catch { $valid = $true }
        if ($valid) { Write-Ok 'Sifre dogrulandi.'; break }
        Write-Err "Sifre yanlis gorunuyor (deneme $try/3)."
        if ($try -eq 3 -and -not (Read-YesNo '    Yine de bu sifreyle devam edilsin mi?')) {
            Write-Err 'Kurulum durduruldu.'
            Read-Host 'Kapatmak icin Enter'
            exit 1
        }
    }
}

# ---------------------------------------------------------------------------
# 3. Uygulama dosyalari
# ---------------------------------------------------------------------------

Next-Step 'Uygulama dosyalari'
foreach ($dir in @($InstallRoot, $AppDir, $ProfileDir, $LogDir)) {
    if (-not (Test-Path $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
}
$sameFolder = ((Resolve-Path $SourceApp).Path.TrimEnd('\').ToLower() -eq $AppDir.TrimEnd('\').ToLower())
if ($sameFolder) {
    Write-Ok 'Kurulu klasorden calisiyor; kopyalama atlandi.'
} else {
    # Bu bilgisayarda degistirilmis ayarlar (config\deney.json), sayaclar (data) ve kayitlar (logs) korunur.
    $excludeFiles = @('*.pyc', '.DS_Store')
    if (Test-Path (Join-Path $AppDir 'config\deney.json')) { $excludeFiles += 'deney.json' }
    $roboArgs = @("`"$SourceApp`"", "`"$AppDir`"", '/E', '/R:2', '/W:2', '/NFL', '/NDL', '/NP', '/NJH',
        '/XD', '.venv', 'data', 'logs', '__pycache__', '.git', 'node_modules', 'giydirme', '.claude',
        '/XF') + $excludeFiles
    $code = Invoke-Quiet 'robocopy.exe' $roboArgs
    if ($code -lt 8) {
        Write-Ok "Dosyalar kopyalandi: $AppDir"
        if ($excludeFiles -contains 'deney.json') { Write-Ok 'Bu bilgisayardaki config\deney.json korundu.' }
    } else {
        Write-Err "Kopyalama hatasi (robocopy $code). Ayrinti: $(Get-Content (Join-Path $env:TEMP 'ayna-out.txt') -Tail 5 -ErrorAction SilentlyContinue)"
        if (-not (Read-YesNo '    Yine de devam edilsin mi?')) { try { Stop-Transcript | Out-Null } catch { }; exit 1 }
    }
}
foreach ($dir in @((Join-Path $AppDir 'data'), (Join-Path $AppDir 'logs'))) {
    if (-not (Test-Path $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
}
Get-ChildItem -Path $KioskDir -File -ErrorAction SilentlyContinue | ForEach-Object { try { Unblock-File -Path $_.FullName -ErrorAction Stop } catch { } }

# ---------------------------------------------------------------------------
# 4. Python
# ---------------------------------------------------------------------------

Next-Step "Python $PythonVersion"

function Find-SystemPython {
    # Kiosk hesabi baska bir kullanicinin klasorundeki Python'u kullanamaz: yalnizca tum kullanicilar icin kurulani kabul et.
    $candidates = @()
    try {
        $out = & py "-$PythonVersion" -c "import sys; print(sys.executable)" 2>$null
        if ($LASTEXITCODE -eq 0 -and $out) { $candidates += $out.Trim() }
    } catch { }
    $short = $PythonVersion.Replace('.', '')
    $candidates += (Join-Path $env:ProgramFiles "Python$short\python.exe")
    foreach ($c in $candidates) {
        if ($c -and (Test-Path $c) -and -not $c.ToLower().StartsWith('c:\users\')) { return $c }
    }
    return $null
}

$basePython = Find-SystemPython
if ($basePython) {
    Write-Ok "Python hazir: $basePython"
} else {
    $installer = Get-ChildItem -Path (Join-Path $UsbRoot 'python') -Filter "python-$PythonVersion*-amd64.exe" -File -ErrorAction SilentlyContinue |
        Sort-Object Name -Descending | Select-Object -First 1
    if (-not $installer) {
        Write-Host "    USB'de Python kurulum dosyasi yok; python.org'dan indiriliyor..."
        $target = Join-Path $env:TEMP 'python-kurulum.exe'
        try {
            [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
            $ProgressPreference = 'SilentlyContinue'
            Invoke-WebRequest -Uri $PythonInstallUrl -OutFile $target -UseBasicParsing -TimeoutSec 600
            $installer = Get-Item $target
            Write-Ok 'Indirildi.'
        } catch {
            Write-Err "Python indirilemedi: $($_.Exception.Message)"
        }
    }
    if ($installer) {
        Write-Host "    Kuruluyor: $($installer.Name) (tum kullanicilar icin, 1-3 dakika)..."
        $code = Invoke-Quiet $installer.FullName @('/quiet', 'InstallAllUsers=1', 'PrependPath=0', 'Include_launcher=1',
            'InstallLauncherAllUsers=1', 'Include_test=0', 'Include_doc=0', 'Shortcuts=0')
        $basePython = Find-SystemPython
        if ($basePython) { Write-Ok "Python kuruldu: $basePython" } else { Write-Err "Python kurulamadi (cikis kodu $code)." }
    }
    if (-not $basePython) {
        Write-Err 'Python olmadan sergi calismaz.'
        Write-Host "    Cozum: python.org'dan 'Windows installer (64-bit)' $PythonVersion indirip USB'deki 'python' klasorune koyun,"
        Write-Host '    sonra 1_KUR.bat''i tekrar calistirin.'
        Read-Host 'Kapatmak icin Enter'
        try { Stop-Transcript | Out-Null } catch { }
        exit 1
    }
}

# ---------------------------------------------------------------------------
# 5. Python ortami ve paketler
# ---------------------------------------------------------------------------

Next-Step 'Python ortami ve paketler (CUDA)'
$venvDir = Join-Path $AppDir '.venv'
$venvOk = $false
if (Test-Path $Python) {
    $null = & $Python -c "import sys" 2>$null
    $venvOk = ($LASTEXITCODE -eq 0)
    if (-not $venvOk) { Write-Warn 'Mevcut Python ortami bozuk; yeniden olusturuluyor.'; Remove-Item $venvDir -Recurse -Force -ErrorAction SilentlyContinue }
}
if (-not $venvOk) {
    & $basePython -m venv $venvDir
    if (-not (Test-Path $Python)) {
        Write-Err 'Python ortami olusturulamadi.'
        Read-Host 'Kapatmak icin Enter'
        try { Stop-Transcript | Out-Null } catch { }
        exit 1
    }
    Write-Ok "Ortam olusturuldu: $venvDir"
}

$env:PIP_DISABLE_PIP_VERSION_CHECK = '1'
$env:PYTHONUTF8 = '1'
& $Python -m pip install --upgrade pip --quiet
$requirements = Join-Path $AppDir 'requirements.txt'
$wheelDir = Join-Path $UsbRoot 'paketler'
$offline = (Test-Path $wheelDir) -and (@(Get-ChildItem -Path $wheelDir -Filter '*.whl' -ErrorAction SilentlyContinue).Count -gt 0)

$torchCuda = (& $Python -c "import torch; print(torch.__version__ if torch.version.cuda else '')" 2>$null)
$needTorch = -not ($torchCuda -and $torchCuda.StartsWith('2.8.0'))
$pipOk = $true
if ($offline) {
    Write-Host "    USB'deki paket klasorunden kuruluyor (internet gerekmez): $wheelDir"
    if ($needTorch) { & $Python -m pip install --no-index --find-links $wheelDir @TorchPackages; if ($LASTEXITCODE -ne 0) { $pipOk = $false } }
    & $Python -m pip install --no-index --find-links $wheelDir -r $requirements
    if ($LASTEXITCODE -ne 0) { $pipOk = $false }
} else {
    if ($needTorch) {
        Write-Host '    CUDA''li torch indiriliyor (~2.5 GB; ekranda ilerleme gorunur)...'
        & $Python -m pip install @TorchPackages --index-url $TorchIndexUrl
        if ($LASTEXITCODE -ne 0) { $pipOk = $false }
    } else {
        Write-Ok "CUDA'li torch zaten kurulu ($torchCuda)."
    }
    Write-Host '    Diger paketler kuruluyor...'
    & $Python -m pip install -r $requirements
    if ($LASTEXITCODE -ne 0) { $pipOk = $false }
}
if ($pipOk) { Write-Ok 'Paketler kuruldu.' }
else {
    Write-Err 'Bazi paketler kurulamadi (yukaridaki kirmizi satirlar).'
    Write-Host '    Ag SSL filtresi engelliyorsa: paketleri baska bir bilgisayarda indirip (scripts\paket_indir.sh)'
    Write-Host '    USB''deki "paketler" klasorune koyun ve 4_GUNCELLE.bat''i calistirin. Ayrinti: OKU_BENI.txt'
}

$cuda = (& $Python -c "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')" 2>$null)
if ($cuda) { Write-Ok "CUDA calisiyor: $cuda" }
else { Write-Warn 'torch ekran kartini goremiyor. NVIDIA surucusunu guncelleyin; yas tahmini su an CPU ile (yavas) calisir.' }

Push-Location $AppDir
$null = & $Python -c "import src.server" 2>&1
$importOk = ($LASTEXITCODE -eq 0)
Pop-Location
if ($importOk) { Write-Ok 'Uygulama yuklenebiliyor.' } else { Write-Err 'Uygulama yuklenemedi; 2_TANI.bat ile ayrintiya bakin.' }

# Kiosk hesabi kayit ve sayac dosyalarini yazabilmeli
if ($kioskUser) {
    foreach ($dir in @($InstallRoot, (Join-Path $AppDir 'data'), (Join-Path $AppDir 'logs'), $ProfileDir, $LogDir)) {
        $null = Invoke-Quiet 'icacls.exe' @("`"$dir`"", '/grant', "`"$($kioskUser):(OI)(CI)M`"", '/Q')
    }
}

if ($Update) {
    Write-Host ''
    Start-Exhibit
    Write-Host ''
    Write-Host '=================================================================' -ForegroundColor Green
    Write-Host '   GUNCELLEME TAMAMLANDI' -ForegroundColor Green
    Write-Host '=================================================================' -ForegroundColor Green
    try { Stop-Transcript | Out-Null } catch { }
    exit 0
}

# ---------------------------------------------------------------------------
# 6. Google Chrome
# ---------------------------------------------------------------------------

Next-Step 'Google Chrome ve kiosk ayarlari'

function Find-Chrome {
    foreach ($path in @(
        (Join-Path $env:ProgramFiles 'Google\Chrome\Application\chrome.exe'),
        (Join-Path ${env:ProgramFiles(x86)} 'Google\Chrome\Application\chrome.exe'))) {
        if ($path -and (Test-Path $path)) { return $path }
    }
    return $null
}

$chromePath = Find-Chrome
if ($chromePath) {
    Write-Ok "Chrome hazir: $chromePath"
} else {
    $installer = Get-ChildItem -Path (Join-Path $UsbRoot 'chrome') -File -ErrorAction SilentlyContinue |
        Where-Object { $_.Extension -match '^\.(msi|exe)$' } | Select-Object -First 1
    if (-not $installer) {
        Write-Host "    USB'de Chrome kurulum dosyasi yok; internetten indiriliyor..."
        $target = Join-Path $env:TEMP 'chrome-kurulum.msi'
        try {
            [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
            $ProgressPreference = 'SilentlyContinue'
            Invoke-WebRequest -Uri 'https://dl.google.com/dl/chrome/install/googlechromestandaloneenterprise64.msi' -OutFile $target -UseBasicParsing -TimeoutSec 600
            $installer = Get-Item $target
            Write-Ok 'Indirildi.'
        } catch {
            Write-Err "Chrome indirilemedi: $($_.Exception.Message)"
        }
    }
    if ($installer) {
        Write-Host "    Kuruluyor: $($installer.Name)..."
        if ($installer.Extension -eq '.msi') { $code = Invoke-Quiet 'msiexec.exe' @('/i', "`"$($installer.FullName)`"", '/qn', '/norestart') }
        else { $code = Invoke-Quiet $installer.FullName @('/silent', '/install') }
        Start-Sleep -Seconds 5
        $chromePath = Find-Chrome
        if ($chromePath) { Write-Ok "Chrome kuruldu: $chromePath" } else { Write-Err "Chrome kurulamadi (cikis kodu $code)." }
    }
    if (-not $chromePath) {
        Write-Err 'Chrome olmadan ekran acilmaz. "Chrome Enterprise MSI (64 bit)" dosyasini USB''deki "chrome" klasorune koyup tekrar calistirin.'
        if (-not (Read-YesNo '    Yine de kalan adimlarla devam edilsin mi?')) { try { Stop-Transcript | Out-Null } catch { }; exit 1 }
    }
}

$policyPath = 'HKLM:\SOFTWARE\Policies\Google\Chrome'
$policies = [ordered]@{
    'HideFirstRunExperience'                 = 1
    'DefaultBrowserSettingEnabled'           = 0
    'BrowserSignin'                          = 0
    'SyncDisabled'                           = 1
    'PasswordManagerEnabled'                 = 0
    'AutofillAddressEnabled'                 = 0
    'AutofillCreditCardEnabled'              = 0
    'TranslateEnabled'                       = 0
    'SpellcheckEnabled'                      = 0
    'SearchSuggestEnabled'                   = 0
    'MetricsReportingEnabled'                = 0
    'PromotionalTabsEnabled'                 = 0
    'BackgroundModeEnabled'                  = 0
    'CommandLineFlagSecurityWarningsEnabled' = 0
    'AutoplayAllowed'                        = 1
    'DownloadRestrictions'                   = 3
    'PrintingEnabled'                        = 0
    'AllowFileSelectionDialogs'              = 0
    'IncognitoModeAvailability'              = 1
    'DeveloperToolsAvailability'             = 2
    'DefaultNotificationsSetting'            = 2
    'DefaultGeolocationSetting'              = 2
    # Kamerayi Python kullanir; Chrome hic kamera ya da mikrofon acmasin
    'AudioCaptureAllowed'                    = 0
    'VideoCaptureAllowed'                    = 0
}
try {
    foreach ($key in $policies.Keys) { Set-RegValue -Path $policyPath -Name $key -Value $policies[$key] }
    Write-Ok 'Ceviri, sifre, indirme, yazdirma, oturum acma, bildirim ve Chrome kamera erisimi kapatildi.'
} catch {
    Write-Err "Chrome ayarlari yazilamadi: $($_.Exception.Message)"
}

# ---------------------------------------------------------------------------
# 7. Bekci gorevi ve kisayol
# ---------------------------------------------------------------------------

Next-Step 'Bekci gorevi ve masaustu kisayolu'

$taskUser = "$env:COMPUTERNAME\$kioskUser"
$vbs = Join-Path $KioskDir 'gizli-calistir.vbs'
$taskXml = @"
<?xml version="1.0" encoding="UTF-16"?>
<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
  <RegistrationInfo>
    <Description>Yapay Zeka Aynasi bekcisi: algi sunucusunu ve kiosk Chrome'unu acik ve saglikli tutar. Kaldirmak icin USB'deki 3_KALDIR.bat.</Description>
  </RegistrationInfo>
  <Triggers>
    <LogonTrigger>
      <Enabled>true</Enabled>
      <UserId>$taskUser</UserId>
      <Delay>PT10S</Delay>
      <Repetition>
        <Interval>PT1M</Interval>
        <StopAtDurationEnd>false</StopAtDurationEnd>
      </Repetition>
    </LogonTrigger>
  </Triggers>
  <Principals>
    <Principal id="Author">
      <UserId>$taskUser</UserId>
      <LogonType>InteractiveToken</LogonType>
      <RunLevel>LeastPrivilege</RunLevel>
    </Principal>
  </Principals>
  <Settings>
    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>
    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>
    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>
    <AllowHardTerminate>true</AllowHardTerminate>
    <StartWhenAvailable>true</StartWhenAvailable>
    <RunOnlyIfNetworkAvailable>false</RunOnlyIfNetworkAvailable>
    <IdleSettings>
      <StopOnIdleEnd>false</StopOnIdleEnd>
      <RestartOnIdle>false</RestartOnIdle>
    </IdleSettings>
    <AllowStartOnDemand>true</AllowStartOnDemand>
    <Enabled>true</Enabled>
    <Hidden>false</Hidden>
    <RunOnlyIfIdle>false</RunOnlyIfIdle>
    <WakeToRun>false</WakeToRun>
    <ExecutionTimeLimit>PT5M</ExecutionTimeLimit>
    <Priority>7</Priority>
  </Settings>
  <Actions Context="Author">
    <Exec>
      <Command>wscript.exe</Command>
      <Arguments>//B //Nologo "$vbs" "$(Join-Path $KioskDir 'bekci.ps1')"</Arguments>
      <WorkingDirectory>$KioskDir</WorkingDirectory>
    </Exec>
  </Actions>
</Task>
"@
$xmlPath = Join-Path $LogDir 'bekci-gorevi.xml'
[IO.File]::WriteAllText($xmlPath, $taskXml, [Text.Encoding]::Unicode)
$code = Invoke-Quiet 'schtasks.exe' @('/Create', '/TN', "`"$TaskName`"", '/XML', "`"$xmlPath`"", '/F')
if ($code -eq 0) { Write-Ok "Gorev kuruldu: '$TaskName' ($kioskUser oturum acinca baslar, her dakika kontrol eder)" }
else { Write-Err "Gorev kurulamadi (schtasks $code): $(Get-Content (Join-Path $env:TEMP 'ayna-err.txt') -Raw -ErrorAction SilentlyContinue)" }

try {
    $shell = New-Object -ComObject WScript.Shell
    $lnk = $shell.CreateShortcut((Join-Path $env:PUBLIC 'Desktop\Yapay Zeka Aynasi - Baslat.lnk'))
    $lnk.TargetPath = 'wscript.exe'
    $lnk.Arguments = "//B //Nologo `"$vbs`" `"$(Join-Path $KioskDir 'baslat.ps1')`""
    $lnk.WorkingDirectory = $KioskDir
    $lnk.Description = 'Bakim modundan cikar ve sergiyi baslatir'
    $lnk.Save()
    Write-Ok 'Masaustu kisayolu: "Yapay Zeka Aynasi - Baslat" (bakimdan sonra sergiyi acar).'
} catch {
    Write-Warn "Kisayol olusturulamadi: $($_.Exception.Message)"
}

# ---------------------------------------------------------------------------
# 8. Otomatik oturum acma
# ---------------------------------------------------------------------------

Next-Step 'Otomatik oturum acma'
$winlogon = 'HKLM:\SOFTWARE\Microsoft\Windows NT\CurrentVersion\Winlogon'
try {
    Set-RegValue -Path $winlogon -Name 'AutoAdminLogon' -Value '1' -Type 'String'
    Set-RegValue -Path $winlogon -Name 'DefaultUserName' -Value $kioskUser -Type 'String'
    Set-RegValue -Path $winlogon -Name 'DefaultDomainName' -Value $env:COMPUTERNAME -Type 'String'
    Set-RegValue -Path $winlogon -Name 'DefaultPassword' -Value $kioskPassword -Type 'String'
    Remove-ItemProperty -Path $winlogon -Name 'AutoLogonCount' -ErrorAction SilentlyContinue
    Write-Ok "Bilgisayar acilinca '$kioskUser' hesabiyla otomatik oturum acilacak."
    Write-Host '    Not: etki alani ilkesi bunu ezebilir; yeniden baslatip deneyin. Olmazsa OKU_BENI.txt > Bilgi islem.' -ForegroundColor Gray
} catch {
    Write-Err "Otomatik oturum ayarlanamadi: $($_.Exception.Message)"
}
$kioskPassword = $null

# ---------------------------------------------------------------------------
# 9. Guc, acilis, guncelleme ve kamera izni
# ---------------------------------------------------------------------------

Next-Step 'Guc, acilis, guncelleme ve kamera ayarlari'
$null = Invoke-Quiet 'powercfg.exe' @('/change', 'monitor-timeout-ac', '0')
$null = Invoke-Quiet 'powercfg.exe' @('/change', 'standby-timeout-ac', '0')
$null = Invoke-Quiet 'powercfg.exe' @('/change', 'hibernate-timeout-ac', '0')
$null = Invoke-Quiet 'powercfg.exe' @('/change', 'disk-timeout-ac', '0')
$null = Invoke-Quiet 'powercfg.exe' @('/hibernate', 'off')
$null = Invoke-Quiet 'powercfg.exe' @('/setacvalueindex', 'SCHEME_CURRENT', 'SUB_NONE', 'CONSOLELOCK', '0')
# USB secici askiya alma kapali: Windows kamerayi "bosta" sanip kapatmasin
$null = Invoke-Quiet 'powercfg.exe' @('/setacvalueindex', 'SCHEME_CURRENT', '2a737441-1930-4402-8d77-b2bebba308a3', '48e6b7a6-50f5-4782-a5d4-53bb8f07e226', '0')
$null = Invoke-Quiet 'powercfg.exe' @('/setactive', 'SCHEME_CURRENT')
Write-Ok 'Uyku, ekran kapanmasi, hizli baslatma ve USB askiya alma kapatildi.'

$c1 = Invoke-Quiet 'bcdedit.exe' @('/set', '{current}', 'bootstatuspolicy', 'ignoreallfailures')
$c2 = Invoke-Quiet 'bcdedit.exe' @('/set', '{current}', 'recoveryenabled', 'No')
if ($c1 -eq 0 -and $c2 -eq 0) { Write-Ok 'Elektrik kesintisi sonrasi onarim ekrani kapatildi.' }
else { Write-Warn 'Onarim ekrani ayari yapilamadi (BitLocker/ilke olabilir; kritik degil).' }

try {
    Set-RegValue -Path 'HKLM:\SOFTWARE\Microsoft\Windows\Windows Error Reporting' -Name 'DontShowUI' -Value 1
    $wu = 'HKLM:\SOFTWARE\Policies\Microsoft\Windows\WindowsUpdate'
    Set-RegValue -Path "$wu\AU" -Name 'NoAutoRebootWithLoggedOnUsers' -Value 1
    Set-RegValue -Path $wu -Name 'SetActiveHours' -Value 1
    Set-RegValue -Path $wu -Name 'ActiveHoursStart' -Value 7
    Set-RegValue -Path $wu -Name 'ActiveHoursEnd' -Value 22
    Set-RegValue -Path 'HKLM:\SOFTWARE\Policies\Microsoft\Windows\CloudContent' -Name 'DisableWindowsConsumerFeatures' -Value 1
    # Yeni kiosk hesabinin ilk oturumunda "gizlilik ayarlarini secin" ekrani cikip sergiyi beklemesin
    Set-RegValue -Path 'HKLM:\SOFTWARE\Policies\Microsoft\Windows\OOBE' -Name 'DisablePrivacyExperience' -Value 1
    Set-RegValue -Path 'HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\Policies\System' -Name 'EnableFirstLogonAnimation' -Value 0
    Write-Ok 'Hata pencereleri ve ilk oturum ekranlari kapatildi; guncelleme yeniden baslatmasi 07:00-22:00 disina alindi.'
} catch {
    Write-Warn "Bazi Windows ayarlari yazilamadi: $($_.Exception.Message)"
}
try {
    Set-RegValue -Path 'HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\CapabilityAccessManager\ConsentStore\webcam' -Name 'Value' -Value 'Allow' -Type 'String'
    Write-Ok 'Windows kamera izni acildi (masaustu uygulamalari).'
} catch {
    Write-Warn "Kamera izni yazilamadi: $($_.Exception.Message)"
}

# ---------------------------------------------------------------------------
# 10. Uzak masaustu (RustDesk)
# ---------------------------------------------------------------------------

Next-Step 'Uzak masaustu (RustDesk)'
$rustDir = Join-Path $env:ProgramFiles 'RustDesk'
$rustExe = Join-Path $rustDir 'rustdesk.exe'
$remoteId = ''
$remotePassword = ''

function New-RandomPassword {
    param([int]$Length = 10)
    $chars = 'ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnpqrstuvwxyz23456789'.ToCharArray()
    $bytes = New-Object byte[] $Length
    [System.Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($bytes)
    return -join ($bytes | ForEach-Object { $chars[$_ % $chars.Length] })
}

function Get-RustDeskId {
    try { Push-Location $rustDir; $raw = (& $rustExe --get-id | Out-String).Trim() } catch { $raw = '' } finally { Pop-Location }
    if ($raw -match '(\d{6,12})') { return $Matches[1] }
    return ''
}

if (-not (Test-Path $rustExe)) {
    $rustInstaller = Get-ChildItem -Path (Join-Path $UsbRoot 'rustdesk') -Filter 'rustdesk*.exe' -File -ErrorAction SilentlyContinue |
        Sort-Object Name -Descending | Select-Object -First 1
    if ($rustInstaller) {
        Write-Host "    Kuruluyor: $($rustInstaller.Name) (1-2 dakika)..."
        Start-Process -FilePath $rustInstaller.FullName -ArgumentList '--silent-install'
        for ($i = 0; $i -lt 60 -and -not (Test-Path $rustExe); $i++) { Start-Sleep -Seconds 2 }
        Start-Sleep -Seconds 15
    } else {
        Write-Warn 'USB''deki "rustdesk" klasorunde kurulum dosyasi yok; uzak masaustu atlandi.'
    }
}

if (Test-Path $rustExe) {
    Write-Ok "RustDesk kurulu: $rustExe"
    $service = Get-Service -Name 'RustDesk' -ErrorAction SilentlyContinue
    if (-not $service) {
        Start-Process -FilePath $rustExe -ArgumentList '--install-service' -WorkingDirectory $rustDir
        Start-Sleep -Seconds 20
        $service = Get-Service -Name 'RustDesk' -ErrorAction SilentlyContinue
    }
    if ($service) {
        for ($i = 0; $i -lt 30 -and (Get-Service -Name 'RustDesk').Status -ne 'Running'; $i++) {
            Start-Service -Name 'RustDesk' -ErrorAction SilentlyContinue
            Start-Sleep -Seconds 2
        }
        $null = Invoke-Quiet 'sc.exe' @('config', 'RustDesk', 'start=', 'auto')
        $null = Invoke-Quiet 'sc.exe' @('failure', 'RustDesk', 'reset=', '86400', 'actions=', 'restart/60000/restart/60000/restart/60000')
        Write-Ok "RustDesk servisi: $((Get-Service -Name 'RustDesk').Status)"
    } else {
        Write-Err 'RustDesk servisi kurulamadi.'
    }

    $suggested = New-RandomPassword
    $typed = Read-Host "    Uzaktan baglanma sifresi (Enter = bu rastgele guclu sifre: $suggested)"
    if ([string]::IsNullOrWhiteSpace($typed)) { $remotePassword = $suggested }
    elseif ($typed.Length -lt 8 -or $typed -match '[\s"''`]') { Write-Warn 'En az 8 karakter, bosluk/tirnak olmadan. Rastgele sifre kullaniliyor.'; $remotePassword = $suggested }
    else { $remotePassword = $typed.Trim() }
    try { Push-Location $rustDir; & $rustExe --password $remotePassword | Out-Null; Write-Ok 'Kalici sifre ayarlandi.' }
    catch { Write-Err "Sifre ayarlanamadi: $($_.Exception.Message)" }
    finally { Pop-Location }

    for ($i = 0; $i -lt 8 -and -not $remoteId; $i++) { $remoteId = Get-RustDeskId; if (-not $remoteId) { Start-Sleep -Seconds 5 } }
    $remoteFile = Join-Path $ReportDir ("UZAK_MASAUSTU-{0}.txt" -f $env:COMPUTERNAME)
    $remoteText = @(
        'YAPAY ZEKA AYNASI - UZAK MASAUSTU (RustDesk)',
        '============================================',
        ("Bilgisayar : {0}" -f $env:COMPUTERNAME),
        ("ID         : {0}" -f $(if ($remoteId) { $remoteId } else { 'alinamadi - kioskta RustDesk penceresini acip bakin' })),
        ("Sifre      : {0}" -f $remotePassword),
        ("Tarih      : {0}" -f (Get-Date -Format 'dd.MM.yyyy HH:mm')),
        '',
        'Bu dosyada sifre yazili. Bilgileri kendine not ettikten sonra USB''den sil.'
    )
    try { [IO.File]::WriteAllLines($remoteFile, $remoteText, (New-Object System.Text.UTF8Encoding $true)); Write-Ok "Baglanti bilgileri USB'ye yazildi: $remoteFile" }
    catch { Write-Warn "Baglanti bilgileri yazilamadi: $($_.Exception.Message)" }
    Write-Host ''
    Write-Host ("    RustDesk ID   : {0}" -f $(if ($remoteId) { $remoteId } else { '(alinamadi)' })) -ForegroundColor Green
    Write-Host ("    RustDesk sifre: {0}" -f $remotePassword) -ForegroundColor Green
}

# ---------------------------------------------------------------------------
# Ozet
# ---------------------------------------------------------------------------

Write-Host ''
Write-Host '=================================================================' -ForegroundColor Green
Write-Host '   KURULUM TAMAMLANDI' -ForegroundColor Green
Write-Host '=================================================================' -ForegroundColor Green
Write-Host "   Kiosk hesabi : $kioskUser (otomatik oturum)"
Write-Host "   Uygulama     : $AppDir"
Write-Host "   Ekran karti  : $(if ($cuda) { $cuda } else { 'CUDA yok (CPU)' })"
Write-Host "   Bekci        : her dakika; kayitlar $LogDir"
Write-Host ("   Uzak masaustu: {0}" -f $(if ($remoteId) { "RustDesk $remoteId" } else { '(yok)' }))
Write-Host "   Raporlar     : $ReportDir"
Write-Host ''
Write-Host '   ELLE YAPILACAKLAR (OKU_BENI.txt):' -ForegroundColor Yellow
Write-Host '   - BIOS: "After Power Loss" = "Power On" (fis takilinca kendiliginden acilsin)' -ForegroundColor Yellow
Write-Host '   - TV: Ekran kaydirma ACIK, otomatik kapanma KAPALI; gece kumandayla kapatin' -ForegroundColor Yellow
Write-Host '   - Etki alani: bilgi isleme ilke istisnalarini sorun' -ForegroundColor Yellow
Write-Host ''
try { Stop-Transcript | Out-Null } catch { }

if (Read-YesNo 'Test icin bilgisayar simdi yeniden baslatilsin mi?') { Restart-Computer -Force }

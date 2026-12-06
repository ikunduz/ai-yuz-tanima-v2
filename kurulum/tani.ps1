# ============================================================================
# Yapay Zeka Aynasi - Tani (hicbir ayari degistirmez)
# ----------------------------------------------------------------------------
# 2_TANI.bat bunu calistirir; kurulum da basinda ayni kontrolleri yapar.
# Ekran karti, CUDA, Python paketleri, model dosyalari, kamera, belediye
# grup ilkesi (GPO) engelleri ve bekci bilesenlerini kontrol eder.
# Sonucu ekrana ve rapor klasorune yazar.
# ============================================================================

$ErrorActionPreference = 'Continue'
. (Join-Path $PSScriptRoot 'ayarlar.ps1')

$script:TaniLines = New-Object System.Collections.Generic.List[string]
$script:TaniProblems = 0

function Write-TaniLine {
    param([string]$Status, [string]$Text)
    $colors = @{ 'OK' = 'Green'; '!' = 'Yellow'; 'X' = 'Red'; 'i' = 'Gray' }
    $label = switch ($Status) { 'OK' { '[OK]' } '!' { '[!] ' } 'X' { '[X] ' } default { '    ' } }
    if ($Status -eq 'X' -or $Status -eq '!') { $script:TaniProblems++ }
    $line = "    $label $Text"
    Write-Host $line -ForegroundColor $colors[$Status]
    $script:TaniLines.Add($line)
}

function Write-TaniHeader {
    param([string]$Text)
    Write-Host ''
    Write-Host "  $Text" -ForegroundColor Cyan
    $script:TaniLines.Add('')
    $script:TaniLines.Add("  $Text")
}

function Get-RegValue {
    param([string]$Path, [string]$Name)
    try { return (Get-ItemProperty -Path $Path -Name $Name -ErrorAction Stop).$Name } catch { return $null }
}

function Invoke-PythonJson {
    param([string]$Code, [int]$TimeoutSec = 120)
    if (-not (Test-Path $Python)) { return $null }
    $tmp = Join-Path $env:TEMP ("ayna-tani-{0}.py" -f [guid]::NewGuid().ToString('N'))
    $out = Join-Path $env:TEMP ("ayna-tani-{0}.txt" -f [guid]::NewGuid().ToString('N'))
    try {
        [IO.File]::WriteAllText($tmp, $Code, (New-Object System.Text.UTF8Encoding $false))
        $p = Start-Process -FilePath $Python -ArgumentList @("`"$tmp`"") -WorkingDirectory $AppDir -NoNewWindow -PassThru `
            -RedirectStandardOutput $out -RedirectStandardError ($out + '.err')
        if (-not $p.WaitForExit($TimeoutSec * 1000)) { try { $p.Kill() } catch { }; return @{ error = 'zaman asimi' } }
        # Libraries may print notices; the answer is the last JSON line
        $text = (Get-Content -Path $out -ErrorAction SilentlyContinue | Where-Object { $_.Trim().StartsWith('{') } | Select-Object -Last 1)
        if (-not $text) {
            $err = (Get-Content -Path ($out + '.err') -Raw -ErrorAction SilentlyContinue)
            return @{ error = ($err -split "`n" | Where-Object { $_.Trim() } | Select-Object -Last 1) }
        }
        return ($text | ConvertFrom-Json)
    } catch {
        return @{ error = $_.Exception.Message }
    } finally {
        Remove-Item $tmp, $out, ($out + '.err') -Force -ErrorAction SilentlyContinue
    }
}

function Get-ServerHealth {
    try {
        $req = [System.Net.HttpWebRequest]::Create($HealthUrl)
        $req.Proxy = $null
        $req.Timeout = 4000
        $resp = $req.GetResponse()
        $reader = New-Object IO.StreamReader($resp.GetResponseStream())
        $json = $reader.ReadToEnd() | ConvertFrom-Json
        $resp.Close()
        return $json
    } catch [System.Net.WebException] {
        if ($_.Exception.Response) {
            try {
                $reader = New-Object IO.StreamReader($_.Exception.Response.GetResponseStream())
                return ($reader.ReadToEnd() | ConvertFrom-Json)
            } catch { }
        }
        return $null
    } catch {
        return $null
    }
}

# ---------------------------------------------------------------------------

function Test-AynaSystem {
    Write-TaniHeader 'Bilgisayar'
    try {
        $os = Get-CimInstance Win32_OperatingSystem
        $cs = Get-CimInstance Win32_ComputerSystem
        Write-TaniLine 'i' ("{0} (surum {1})" -f $os.Caption, $os.Version)
        Write-TaniLine 'i' ("Bellek {0:N0} GB" -f ($cs.TotalPhysicalMemory / 1GB))
        if ($cs.PartOfDomain) {
            Write-TaniLine '!' 'Bilgisayar bir etki alanina (domain) bagli. Grup ilkesi kiosk ayarlarini ezebilir; asagidaki GPO kontrollerine bakin.'
        } else {
            Write-TaniLine 'OK' 'Etki alanina bagli degil.'
        }
        $disk = Get-CimInstance Win32_LogicalDisk -Filter "DeviceID='C:'"
        $freeGb = $disk.FreeSpace / 1GB
        if ($freeGb -lt 15) { Write-TaniLine '!' ("C: diskinde {0:N1} GB bos; kurulum icin en az 15 GB onerilir." -f $freeGb) }
        else { Write-TaniLine 'OK' ("C: diskinde {0:N0} GB bos." -f $freeGb) }
    } catch {
        Write-TaniLine '!' "Sistem bilgisi okunamadi: $($_.Exception.Message)"
    }

    Write-TaniHeader 'Ekran karti'
    $gpus = @(Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue | ForEach-Object { $_.Name })
    foreach ($g in $gpus) { Write-TaniLine 'i' $g }
    $smi = @('C:\Windows\System32\nvidia-smi.exe', (Join-Path $env:ProgramFiles 'NVIDIA Corporation\NVSMI\nvidia-smi.exe')) | Where-Object { Test-Path $_ } | Select-Object -First 1
    if ($smi) {
        $info = (& $smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>$null | Select-Object -First 1)
        if ($info) { Write-TaniLine 'OK' "NVIDIA surucusu calisiyor: $info" }
        else { Write-TaniLine '!' 'nvidia-smi cevap vermedi; NVIDIA surucusunu kontrol edin.' }
    } elseif (@($gpus | Where-Object { $_ -match 'NVIDIA' }).Count -gt 0) {
        Write-TaniLine '!' 'NVIDIA kart var ama nvidia-smi bulunamadi; guncel NVIDIA surucusunu kurun.'
    } else {
        Write-TaniLine 'X' 'NVIDIA ekran karti bulunamadi. Yas tahmini CPU ile yavas calisir.'
    }

    Write-TaniHeader 'Ekran'
    try {
        Add-Type -AssemblyName System.Windows.Forms -ErrorAction Stop
        foreach ($s in [System.Windows.Forms.Screen]::AllScreens) {
            Write-TaniLine 'i' ("{0}: {1}x{2}{3}" -f $s.DeviceName.Trim('\', '.'), $s.Bounds.Width, $s.Bounds.Height, $(if ($s.Primary) { ' (ana ekran)' } else { '' }))
        }
    } catch { }
}

function Test-AynaPolicies {
    Write-TaniHeader 'Grup ilkesi (GPO) ve kiosk engelleri'
    $sys = 'HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\Policies\System'
    $caption = Get-RegValue $sys 'legalnoticecaption'
    $text = Get-RegValue $sys 'legalnoticetext'
    if (($caption -and $caption.Trim()) -or ($text -and $text.Trim())) {
        Write-TaniLine 'X' 'Oturum acmadan once "yasal uyari" penceresi tanimli. Bu pencere otomatik oturum acmayi DURDURUR. Bilgi isleme kaldirtin (bu bilgisayar icin istisna).'
    } else {
        Write-TaniLine 'OK' 'Oturum oncesi yasal uyari penceresi yok.'
    }
    $inactivity = Get-RegValue $sys 'InactivityTimeoutSecs'
    if ($inactivity -and [int]$inactivity -gt 0) {
        Write-TaniLine 'X' ("Ilke {0} sn hareketsizlikte ekrani kilitliyor. Bilgi islemden kapattirin." -f $inactivity)
    } else {
        Write-TaniLine 'OK' 'Hareketsizlikte ekran kilidi ilkesi yok.'
    }
    foreach ($root in @('HKCU:', 'HKLM:')) {
        $pol = "$root\Software\Policies\Microsoft\Windows\Control Panel\Desktop"
        $active = Get-RegValue $pol 'ScreenSaveActive'
        $secure = Get-RegValue $pol 'ScreenSaverIsSecure'
        if ($active -eq '1' -or $secure -eq '1') {
            Write-TaniLine '!' "Ekran koruyucu ilkeyle zorunlu ($root). Kiosk hesabinda ekran koruyucu ve kilit acilabilir."
        }
    }
    $camPolicy = Get-RegValue 'HKLM:\SOFTWARE\Policies\Microsoft\Windows\AppPrivacy' 'LetAppsAccessCamera'
    $camConsent = Get-RegValue 'HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\CapabilityAccessManager\ConsentStore\webcam' 'Value'
    if ($camPolicy -eq 2) {
        Write-TaniLine 'X' 'Ilke uygulamalarin kameraya erisimini ENGELLIYOR (LetAppsAccessCamera=2). Bilgi islemden kaldirtin.'
    } elseif ($camConsent -eq 'Deny') {
        Write-TaniLine 'X' 'Windows kamera izni kapali (Ayarlar > Gizlilik > Kamera). Kurulum bunu acar; ilke geri kapatiyorsa bilgi isleme bildirin.'
    } else {
        Write-TaniLine 'OK' 'Kamera izni ilkeyle engellenmemis.'
    }
    $wl = 'HKLM:\SOFTWARE\Microsoft\Windows NT\CurrentVersion\Winlogon'
    if ((Get-RegValue $wl 'AutoAdminLogon') -eq '1') {
        Write-TaniLine 'OK' ("Otomatik oturum acma acik: {0}\{1}" -f (Get-RegValue $wl 'DefaultDomainName'), (Get-RegValue $wl 'DefaultUserName'))
    } else {
        Write-TaniLine '!' 'Otomatik oturum acma kapali (kurulum acar). Ilke kapatiyorsa elektrik kesintisinden sonra sergi kendiliginden acilmaz.'
    }
    $au = 'HKLM:\SOFTWARE\Policies\Microsoft\Windows\WindowsUpdate\AU'
    if ((Get-RegValue $au 'NoAutoRebootWithLoggedOnUsers') -eq 1) {
        Write-TaniLine 'OK' 'Guncelleme sonrasi oturum aciksa zorla yeniden baslatma kapali.'
    } else {
        Write-TaniLine 'i' 'Windows Update yeniden baslatma ilkesi tanimli degil (kurulum ayarlar; etki alani ilkesi ezebilir).'
    }
}

function Test-AynaApp {
    Write-TaniHeader 'Uygulama'
    if (Test-Path (Join-Path $AppDir 'src\server.py')) { Write-TaniLine 'OK' "Uygulama: $AppDir" }
    else { Write-TaniLine 'X' "Uygulama bulunamadi: $AppDir (1_KUR.bat)"; return }

    $models = @(
        @('models\face_landmarker.task', 'yuz noktalari'),
        @('models\pose_landmarker_full.task', 'dans (poz)'),
        @('models\emotiefflib\enet_b2_7.onnx', 'duygu')
    )
    foreach ($m in $models) {
        if (Test-Path (Join-Path $AppDir $m[0])) { Write-TaniLine 'OK' "Model ($($m[1])): $($m[0])" }
        else { Write-TaniLine 'X' "Model eksik ($($m[1])): $($m[0])" }
    }
    $mivolo = @(Get-ChildItem -Path (Join-Path $AppDir 'models\mivolo_v2') -Recurse -Filter 'model.safetensors' -ErrorAction SilentlyContinue)
    if ($mivolo.Count -gt 0) { Write-TaniLine 'OK' 'Model (yas): MiVOLO v2' } else { Write-TaniLine 'X' 'Model eksik (yas): models\mivolo_v2' }

    if (-not (Test-Path $Python)) { Write-TaniLine 'X' "Python ortami yok: $Python (1_KUR.bat)"; return }
    $code = @'
import json, sys
out = {"python": sys.version.split()[0]}
try:
    import torch
    out["torch"] = torch.__version__
    out["cuda"] = bool(torch.cuda.is_available())
    out["gpu"] = torch.cuda.get_device_name(0) if out["cuda"] else ""
except Exception as exc:
    out["torch_error"] = str(exc)
missing = []
for name in ("mediapipe", "cv2", "aiohttp", "emotiefflib", "transformers", "onnxruntime"):
    try:
        __import__(name)
    except Exception as exc:
        missing.append("%s (%s)" % (name, exc))
out["missing"] = missing
print(json.dumps(out))
'@
    $r = Invoke-PythonJson -Code $code
    if (-not $r -or $r.error) { Write-TaniLine 'X' "Python calistirilamadi: $($r.error)"; return }
    Write-TaniLine 'i' "Python $($r.python), torch $($r.torch)"
    if ($r.torch_error) { Write-TaniLine 'X' "torch yuklenemedi: $($r.torch_error)" }
    elseif ($r.cuda) { Write-TaniLine 'OK' "CUDA calisiyor: $($r.gpu)" }
    else { Write-TaniLine 'X' 'torch CUDA goremiyor; yas tahmini CPU ile yavas olur. 4_GUNCELLE.bat ya da NVIDIA surucusu.' }
    if ($r.missing.Count -gt 0) { foreach ($m in $r.missing) { Write-TaniLine 'X' "Paket yuklenemedi: $m" } }
    else { Write-TaniLine 'OK' 'Python paketleri tamam.' }
}

function Test-AynaCamera {
    Write-TaniHeader 'Kamera'
    $health = Get-ServerHealth
    if ($health) {
        $status = if ($health.ok) { 'OK' } else { '!' }
        Write-TaniLine $status ("Sunucu calisiyor: kamera '{0}', {1} fps, cihaz {2}, calisma {3} sn" -f $health.camera, $health.fps, $health.age.device, $health.uptimeS)
        return
    }
    if (-not (Test-Path $Python)) { return }
    Write-TaniLine 'i' 'Sunucu kapali; kamera dogrudan deneniyor (birkac saniye)...'
    $code = @'
import json, time, cv2
found = []
for index in range(3):
    for backend, name in ((cv2.CAP_MSMF, "MSMF"), (cv2.CAP_DSHOW, "DSHOW")):
        cap = cv2.VideoCapture(index, backend)
        if not cap.isOpened():
            cap.release()
            continue
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        cap.set(cv2.CAP_PROP_FPS, 30)
        ok, frame = cap.read()
        frames, start = 0, time.time()
        while ok and frames < 45:
            ok, frame = cap.read()
            frames += 1
        fps = frames / max(time.time() - start, 1e-3)
        size = "%dx%d" % (frame.shape[1], frame.shape[0]) if ok and frame is not None else "-"
        found.append({"index": index, "backend": name, "size": size, "fps": round(fps, 1)})
        cap.release()
        break
print(json.dumps({"cameras": found}))
'@
    $r = Invoke-PythonJson -Code $code -TimeoutSec 90
    if (-not $r -or $r.error) { Write-TaniLine 'X' "Kamera denenemedi: $($r.error)"; return }
    if ($r.cameras.Count -eq 0) { Write-TaniLine 'X' 'Kamera bulunamadi. USB kablosunu ve Windows kamera iznini kontrol edin.'; return }
    foreach ($c in $r.cameras) {
        $status = if ($c.size -eq '1920x1080' -and $c.fps -ge 24) { 'OK' } else { '!' }
        Write-TaniLine $status ("Kamera {0} ({1}): {2}, {3} fps" -f $c.index, $c.backend, $c.size, $c.fps)
    }
    if (@($r.cameras | Where-Object { $_.index -eq 0 }).Count -eq 0) {
        Write-TaniLine '!' 'Kamera 0 numarada degil. config\deney.json icinde "perception": { "camera_index": N } yazin.'
    }
}

function Test-AynaKiosk {
    Write-TaniHeader 'Kiosk bilesenleri'
    $null = & schtasks.exe /Query /TN "$TaskName" 2>$null
    if ($LASTEXITCODE -eq 0) { Write-TaniLine 'OK' "Bekci gorevi kurulu: $TaskName" } else { Write-TaniLine '!' "Bekci gorevi yok: $TaskName" }
    $chrome = @((Join-Path $env:ProgramFiles 'Google\Chrome\Application\chrome.exe'), (Join-Path ${env:ProgramFiles(x86)} 'Google\Chrome\Application\chrome.exe')) | Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1
    if ($chrome) { Write-TaniLine 'OK' "Chrome: $chrome" } else { Write-TaniLine '!' 'Chrome (tum kullanicilar icin) kurulu degil.' }
    if (Test-Path $MaintenanceFlag) { Write-TaniLine '!' 'Bakim modu acik (data\BAKIM). Masaustundeki "Baslat" kisayolu ya da yeniden baslatma bitirir.' }
    $rd = Get-Service -Name 'RustDesk' -ErrorAction SilentlyContinue
    if ($rd) { Write-TaniLine 'OK' "RustDesk servisi: $($rd.Status)" } else { Write-TaniLine 'i' 'RustDesk kurulu degil (uzak bakim yok).' }
    $bekciLog = Join-Path $LogDir 'bekci.log'
    if (Test-Path $bekciLog) {
        $last = @(Get-Content -Path $bekciLog -Tail 4 -ErrorAction SilentlyContinue)
        foreach ($l in $last) { Write-TaniLine 'i' "bekci: $l" }
    }
}

function Invoke-AynaDiagnostics {
    param([string]$ReportDir, [switch]$Short)
    $script:TaniLines.Clear()
    $script:TaniProblems = 0
    $script:TaniLines.Add(("Yapay Zeka Aynasi - tani raporu  {0}  ({1})" -f (Get-Date -Format 'dd.MM.yyyy HH:mm'), $env:COMPUTERNAME))
    Test-AynaSystem
    Test-AynaPolicies
    if (-not $Short) {
        Test-AynaApp
        Test-AynaCamera
        Test-AynaKiosk
    }
    if ($ReportDir) {
        try {
            if (-not (Test-Path $ReportDir)) { New-Item -ItemType Directory -Path $ReportDir -Force | Out-Null }
            $file = Join-Path $ReportDir ("tani-{0}-{1}.txt" -f $env:COMPUTERNAME, (Get-Date -Format 'yyyyMMdd-HHmmss'))
            [IO.File]::WriteAllLines($file, $script:TaniLines, (New-Object System.Text.UTF8Encoding $true))
            Write-Host ''
            Write-Host "  Rapor kaydedildi: $file" -ForegroundColor Gray
        } catch { }
    }
    return $script:TaniProblems
}

# Dogrudan calistirildiysa (2_TANI.bat) tum kontrolleri yap
if ($MyInvocation.InvocationName -ne '.') {
    $usbRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
    $report = Join-Path $usbRoot 'rapor'
    try { if (-not (Test-Path $report)) { New-Item -ItemType Directory -Path $report -Force | Out-Null } } catch { $report = $LogDir }
    Write-Host '================================================================' -ForegroundColor Cyan
    Write-Host '   Yapay Zeka Aynasi - Tani (hicbir ayar degismez)' -ForegroundColor Cyan
    Write-Host '================================================================' -ForegroundColor Cyan
    $problems = Invoke-AynaDiagnostics -ReportDir $report
    Write-Host ''
    if ($problems -eq 0) { Write-Host '  Sorun bulunmadi.' -ForegroundColor Green }
    else { Write-Host "  $problems uyari / sorun var; [X] ve [!] satirlarina bakin." -ForegroundColor Yellow }
}

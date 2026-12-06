# ============================================================================
# Yapay Zeka Aynasi - Kaldirma
# Bekci gorevini, otomatik oturum acmayi, Chrome kiosk ayarlarini ve masaustu
# kisayolunu kaldirir. C:\YapayZekaAynasi klasorunu silmez (sayaclar, kayitlar
# ve config\deney.json orada kalir); Python, Chrome ve RustDesk de kalir.
# ============================================================================

$ErrorActionPreference = 'Continue'
. (Join-Path $PSScriptRoot 'ayarlar.ps1')

$isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
    [Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $isAdmin) {
    Write-Host 'Yonetici olarak calistirin (3_KALDIR.bat).' -ForegroundColor Red
    Read-Host 'Kapatmak icin Enter'
    exit 1
}

Write-Host 'Yapay Zeka Aynasi kiosk ayarlari kaldiriliyor...' -ForegroundColor Cyan

$p = Start-Process -FilePath 'schtasks.exe' -ArgumentList @('/Delete', '/TN', "`"$TaskName`"", '/F') -NoNewWindow -Wait -PassThru
if ($p.ExitCode -eq 0) { Write-Host "  [OK] Gorev kaldirildi: $TaskName" -ForegroundColor Green }

# Calisan sergiyi durdur (once dongu, sonra Python ve Chrome)
Get-CimInstance Win32_Process -Filter "Name = 'powershell.exe'" -ErrorAction SilentlyContinue |
    Where-Object { $_.CommandLine -and $_.CommandLine.ToLower().Contains('sunucu-dongu.ps1') } |
    ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" -ErrorAction SilentlyContinue |
    Where-Object { $_.CommandLine -and $_.CommandLine.Contains('-m src.server') } |
    ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
Get-CimInstance Win32_Process -Filter "Name = 'chrome.exe'" -ErrorAction SilentlyContinue |
    Where-Object { $_.CommandLine -and $_.CommandLine.ToLower().Contains($ProfileDir.ToLower()) } |
    ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
Write-Host '  [OK] Sergi durduruldu.' -ForegroundColor Green

$winlogon = 'HKLM:\SOFTWARE\Microsoft\Windows NT\CurrentVersion\Winlogon'
Set-ItemProperty -Path $winlogon -Name 'AutoAdminLogon' -Value '0' -ErrorAction SilentlyContinue
Remove-ItemProperty -Path $winlogon -Name 'DefaultPassword' -ErrorAction SilentlyContinue
Write-Host '  [OK] Otomatik oturum acma kapatildi.' -ForegroundColor Green

$policyPath = 'HKLM:\SOFTWARE\Policies\Google\Chrome'
foreach ($name in @(
    'HideFirstRunExperience', 'DefaultBrowserSettingEnabled', 'BrowserSignin', 'SyncDisabled',
    'PasswordManagerEnabled', 'AutofillAddressEnabled', 'AutofillCreditCardEnabled', 'TranslateEnabled',
    'SpellcheckEnabled', 'SearchSuggestEnabled', 'MetricsReportingEnabled', 'PromotionalTabsEnabled',
    'BackgroundModeEnabled', 'CommandLineFlagSecurityWarningsEnabled', 'AutoplayAllowed',
    'DownloadRestrictions', 'PrintingEnabled', 'AllowFileSelectionDialogs', 'IncognitoModeAvailability',
    'DeveloperToolsAvailability', 'DefaultNotificationsSetting', 'DefaultGeolocationSetting',
    'AudioCaptureAllowed', 'VideoCaptureAllowed')) {
    Remove-ItemProperty -Path $policyPath -Name $name -ErrorAction SilentlyContinue
}
Write-Host '  [OK] Chrome kiosk ayarlari kaldirildi.' -ForegroundColor Green

Remove-Item (Join-Path $env:PUBLIC 'Desktop\Yapay Zeka Aynasi - Baslat.lnk') -Force -ErrorAction SilentlyContinue
Write-Host '  [OK] Masaustu kisayolu kaldirildi.' -ForegroundColor Green

Write-Host ''
Write-Host "Tamamlandi. $InstallRoot klasoru duruyor; istemiyorsaniz elle silebilirsiniz." -ForegroundColor Cyan
Write-Host 'Bilgisayar yeniden baslatildiginda normal masaustu acilir.' -ForegroundColor Cyan
Read-Host 'Kapatmak icin Enter'

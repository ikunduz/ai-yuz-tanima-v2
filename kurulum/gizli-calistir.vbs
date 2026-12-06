' Yapay Zeka Aynasi - PowerShell scriptini pencere acmadan calistirir.
' Zamanlanmis gorev ve bekci bunu kullanir; boylece ekranda siyah pencere yanip sonmez.
' Kullanim: wscript //B //Nologo gizli-calistir.vbs <script.ps1> [bekle: 1 | 0]
If WScript.Arguments.Count = 0 Then WScript.Quit 1
waitForIt = True
If WScript.Arguments.Count > 1 Then waitForIt = (WScript.Arguments(1) <> "0")
Set shell = CreateObject("WScript.Shell")
cmd = "powershell.exe -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File """ & WScript.Arguments(0) & """"
exitCode = shell.Run(cmd, 0, waitForIt)
If waitForIt Then WScript.Quit exitCode

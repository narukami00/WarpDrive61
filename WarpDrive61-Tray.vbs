' Silent launcher for WarpDrive61 Windows System Tray (zero console flash).
Option Explicit
Dim shell, fso, scriptDir, trayPy, pythonw, args, i
Set shell = CreateObject("WScript.Shell")
Set fso = CreateObject("Scripting.FileSystemObject")
scriptDir = fso.GetParentFolderName(WScript.ScriptFullName)
trayPy = fso.BuildPath(scriptDir, "moe\warp_tray.py")
pythonw = "C:\Python313\pythonw.exe"
If Not fso.FileExists(pythonw) Then pythonw = "pythonw.exe"
args = ""
For i = 0 To WScript.Arguments.Count - 1
  args = args & " """ & WScript.Arguments(i) & """"
Next
shell.CurrentDirectory = scriptDir
shell.Run """" & pythonw & """ """ & trayPy & """" & args, 0, False

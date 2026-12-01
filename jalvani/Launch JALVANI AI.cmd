@echo off
powershell.exe -NoProfile -File "%~dp0scripts\launch-jalvani.ps1"
if errorlevel 1 pause

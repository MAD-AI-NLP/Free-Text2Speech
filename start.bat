@echo off
rem Double-click to set up (first time) and start freetext2speech.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0freetext2speech.ps1" %*
if errorlevel 1 pause

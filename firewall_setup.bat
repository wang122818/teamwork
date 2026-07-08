@echo off
chcp 65001 >nul

REM ============================================
REM  Open Windows Firewall port 5000 for LAN access
REM  Run this file as Administrator
REM ============================================

netsh advfirewall firewall add rule name="QA_Web_App_5000" dir=in action=allow protocol=TCP localport=5000

echo.
echo [OK] Port 5000 is now open in Windows Firewall.
echo [OK] Other devices on the same WiFi can now access this app.
echo.
pause

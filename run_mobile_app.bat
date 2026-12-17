@echo off
title Fresh Meat Scanner - Mobile AI Server
cd /d "%~dp0"
echo ============================================================
echo   FRESH MEAT SCANNER - Mobile App (MobileNetV2 + Grad-CAM)
echo ============================================================
"%LOCALAPPDATA%\Programs\Python\Python312\python.exe" mobile_app\app.py
pause

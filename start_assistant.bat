@echo off
chcp 65001 >nul
title Ассистент пары
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
py -3.14 zoom_assistant.py
pause

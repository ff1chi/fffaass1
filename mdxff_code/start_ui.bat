@echo off
cd /d "%~dp0"
py -3.12 -X utf8 "%~dp0run_ui.py" %*
if errorlevel 1 (
    echo.
    echo [ERROR] run_ui.py exited with code %errorlevel%
    pause
)

@echo off
cd /d "%~dp0"
echo Watching outputs\complete_train_stdout.txt  (Ctrl+C to stop)
echo.
powershell -NoProfile -Command "Get-Content -Path 'outputs\complete_train_stdout.txt' -Wait -Tail 20"

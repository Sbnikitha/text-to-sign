@echo off
cd /d "%~dp0"
echo ==== complete_train.log ====
powershell -NoProfile -Command "if (Test-Path 'outputs\complete_train.log') { Get-Content 'outputs\complete_train.log' -Tail 12 } else { echo 'no log yet' }"
echo.
echo ==== latest progress ====
powershell -NoProfile -Command "if (Test-Path 'outputs\complete_train_stdout.txt') { Get-Content 'outputs\complete_train_stdout.txt' -Tail 8 } else { echo 'no stdout yet' }"
echo.
echo ==== checkpoint ====
powershell -NoProfile -Command "if (Test-Path 'checkpoints\progressive_pose_meta.json') { Get-Content 'checkpoints\progressive_pose_meta.json' } else { echo 'no pose checkpoint meta' }"
echo.
echo ==== python running? ====
tasklist /fi "IMAGENAME eq python.exe" 2>nul | findstr /i python
if errorlevel 1 echo no python process
echo.
pause

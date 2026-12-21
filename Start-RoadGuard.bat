@echo off
setlocal
cd /d "%~dp0"
title RoadGuard AI - Local preview
echo RoadGuard AI - Local preview for parked tests
echo.
if exist ".venv\Scripts\python.exe" goto dependencies
echo Setting up a project environment. The first run needs internet access.
py -3.12 -m venv .venv
if errorlevel 1 python -m venv .venv
if not exist ".venv\Scripts\python.exe" goto missing
:dependencies
set "PY=.venv\Scripts\python.exe"
"%PY%" -c "import sys; assert sys.version_info >= (3, 10)" >nul 2>&1
if errorlevel 1 goto missing
"%PY%" -c "import streamlit, cv2, numpy, onnxruntime, imageio_ffmpeg, PIL" >nul 2>&1
if errorlevel 1 (
  "%PY%" -m pip install -r requirements.txt
  if errorlevel 1 goto failed
)
"%PY%" -m src.road_scene
if errorlevel 1 goto failed
echo.
echo   1  Review photos or videos, or calibrate a camera
echo   2  USB camera 0
echo   3  USB camera 1
echo   4  Network camera from ROADGUARD_STREAM
echo   5  Exit
echo.
choice /c 12345 /n /m "Choose 1 to 5 "
if errorlevel 5 exit /b 0
if errorlevel 4 goto network
if errorlevel 3 goto second
if errorlevel 2 goto first
"%PY%" -m streamlit run app.py --server.address 127.0.0.1
goto finished
:network
set "SOURCE=--stream"
goto camera
:second
set "SOURCE=--camera 1"
goto camera
:first
set "SOURCE=--camera 0"
:camera
set "CAL="
if not exist camera.json goto run
choice /m "Use camera.json measured with this exact camera and mount"
if not errorlevel 2 set "CAL=--calibration camera.json"
:run
"%PY%" dashcam.py %SOURCE% %CAL% --open
:finished
if errorlevel 1 goto failed
exit /b 0
:missing
echo Install Python 3.12 with the Python launcher, then reopen this file.
:failed
echo Check the message above. Help is in docs\dashcam.md
pause
exit /b 1

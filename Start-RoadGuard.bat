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
echo   1  Review a photo or video
echo   2  USB camera 0 - try this first for a live camera
echo   3  USB camera 1 - try this if 2 opens your laptop camera
echo   4  Wi-Fi camera - direct video address required
echo   5  Test the display with the sample road - no camera needed
echo   6  Play a saved dashcam recording
echo   7  Exit
echo.
choice /c 1234567 /n /m "Choose 1 to 7 "
if errorlevel 7 exit /b 0
if errorlevel 6 goto recording
if errorlevel 5 goto demo
if errorlevel 4 goto network
if errorlevel 3 goto second
if errorlevel 2 goto first
"%PY%" -m streamlit run app.py --server.address 127.0.0.1
goto finished
:recording
set "SOURCE=--recording"
goto camera
:demo
set "SOURCE=--demo"
goto camera
:network
set "SOURCE=--stream"
goto camera
:second
set "SOURCE=--camera 1"
goto camera
:first
set "SOURCE=--camera 0"
:camera
echo Keep this window open. Press Ctrl+C here to stop.
"%PY%" dashcam.py %SOURCE% --open
:finished
if errorlevel 1 goto failed
exit /b 0
:missing
echo Install Python 3.12 with the Python launcher, then reopen this file.
:failed
echo Check the message above. Help is in docs\dashcam.md
pause
exit /b 1

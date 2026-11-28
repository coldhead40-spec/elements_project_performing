@echo off
REM Creates the virtual environment (.venv), installs requirements.txt and downloads the pose model.
REM Double-click this file once, from the project folder.
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment in .venv ...
    py -3 -m venv .venv 2>nul || python -m venv .venv
)
if not exist ".venv\Scripts\python.exe" (
    echo.
    echo Could not create the virtual environment.
    echo Install Python 3.10 - 3.12 from https://www.python.org/downloads/ and tick "Add python.exe to PATH", then run this again.
    pause
    exit /b 1
)

echo Installing requirements ...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo.
    echo Installing the requirements failed. If the error mentions mediapipe, check that your Python is 3.10 - 3.12.
    pause
    exit /b 1
)

if not exist "pose_landmarker_lite.task" (
    echo Downloading the pose model ...
    curl -L -o pose_landmarker_lite.task https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task
)

echo.
echo Done. Run the engine with:
echo     .venv\Scripts\python main_poses.py --camera 0
echo (see README.md for the camera options)
pause

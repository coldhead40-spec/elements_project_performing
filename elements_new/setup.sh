#!/usr/bin/env bash
# Creates the virtual environment (.venv), installs requirements.txt and downloads the pose model.
# Run once from the project folder:  bash setup.sh
set -e
cd "$(dirname "$0")"

if [ ! -x ".venv/bin/python" ]; then
    echo "Creating virtual environment in .venv ..."
    python3 -m venv .venv
fi

echo "Installing requirements ..."
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt

if [ ! -f pose_landmarker_lite.task ]; then
    echo "Downloading the pose model ..."
    curl -L -o pose_landmarker_lite.task \
        https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task
fi

echo
echo "Done. Activate with:  source .venv/bin/activate"
echo "Then run:             python main_poses.py --camera 0"

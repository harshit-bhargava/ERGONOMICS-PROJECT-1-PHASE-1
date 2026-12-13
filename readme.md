# Ergonomics Pose and RULA Assessment

This application analyzes live camera footage or an uploaded video. It estimates body keypoints and joint angles, saves a sample every six seconds, and creates an HTML report with annotated sample frames and an optional RULA assessment form.

## Requirements

- Python 3.12
- Git
- A webcam for live analysis
- macOS or Windows (the video picker uses the native macOS picker or the Windows file dialog)

The YOLO pose model file, `yolov8n-pose.pt`, is included in this repository. The generated `snapshots/` folder contains captured images and reports and is excluded from Git.

MediaPipe is pinned to `0.10.21` in `requirements.txt` because the hand tracker uses that release's `mp.solutions.hands` API. Install with the requirements file rather than installing an unpinned `mediapipe` package separately. The app reports a clear setup message if it detects an incompatible MediaPipe release.

## Windows setup

Open **Command Prompt** and run:

```bat
git clone https://github.com/harshit-bhargava/ERGONOMICS-PROJECT-1-PHASE-1.git
cd ERGONOMICS-PROJECT-1-PHASE-1
py -3.12 -m venv venv
venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python main.py
```

If Windows reports that `py` is not recognized, install Python 3.12 and select the option to add the Python launcher to PATH.

## macOS setup

Open **Terminal** and run:

```bash
git clone https://github.com/harshit-bhargava/ERGONOMICS-PROJECT-1-PHASE-1.git
cd ERGONOMICS-PROJECT-1-PHASE-1
python3.12 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python main.py
```

Install Python 3.12 first if `python3.12` is not available. macOS uses its built-in file picker; Windows uses Python's Tk file dialog.

## Using the application

1. Run `python main.py` from the project folder with the virtual environment activated.
2. Choose **Live Camera** or **Upload Video** in the application window.
3. Set the snapshot interval. For uploaded video, select a supported video file when prompted.
4. During live capture, press **S** to save a sample or **Q** to stop. Video analysis shows its processing progress.
5. After capture or analysis, enter wrist twist and carried load to calculate the time-weighted RULA result. The HTML summary opens in the default browser. Detailed reports and sample images are saved in `snapshots/`.

## Dependencies

Dependencies are listed in `requirements.txt`. Install them inside the virtual environment with `python -m pip install -r requirements.txt`.

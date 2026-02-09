# Air Writing (OpenCV + MediaPipe Tasks)

## Setup (Windows PowerShell, Python 3.13)

```powershell
cd path\to\handsign_recognition
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run

```powershell
python air_writing.py
```

## Model download

On first run, the script downloads the MediaPipe Hand Landmarker model to
`models/hand_landmarker.task`. If your machine is offline, download it manually
and place it there:

```
https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
```

## Troubleshooting

- If the window opens but the camera feed is black or the app exits immediately,
  try a different camera index by editing this line in `air_writing.py`:
  ```python
  cap = cv2.VideoCapture(0)
  ```
  Change `0` to `1` (or `2`).
- Make sure the device has a webcam and no other app is using it.
- On Windows, ensure **Camera access** and **Let desktop apps access your camera**
  are enabled in Settings.

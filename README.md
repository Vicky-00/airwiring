# Air Writing (OpenCV + MediaPipe)

## Setup (Windows PowerShell)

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

## Troubleshooting

- If the window opens but the camera feed is black or the app exits immediately, try a different camera index by editing this line in `air_writing.py`:
  ```python
  cap = cv2.VideoCapture(0)
  ```
  Change `0` to `1` (or `2`).
- Make sure the device has a webcam and no other app is using it.
- On Windows, ensure **Camera access** and **Let desktop apps access your camera** are enabled in Settings.

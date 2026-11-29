@echo off
setlocal
cd /d "%~dp0"
echo ==================================================
echo   Building Study Buddy  (first run: 5-10 minutes)
echo ==================================================
echo.

where python >nul 2>nul
if errorlevel 1 (
    echo Python wasn't found.
    echo Open "Anaconda Prompt" from the Start menu, then type:
    echo     cd /d "%~dp0"
    echo     build_exe.bat
    pause
    exit /b 1
)

if not exist .venv (
    echo [1/5] Creating a clean Python environment in .venv ...
    python -m venv .venv || goto :failed
)

echo [2/5] Installing libraries ...
.venv\Scripts\python -m pip install --upgrade pip >nul
.venv\Scripts\python -m pip install -r requirements.txt pyinstaller || goto :failed

echo [3/5] Getting the face model ...
if not exist models\face_landmarker.task (
    curl -L --fail -o models\face_landmarker.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task || goto :failed
)

echo [4/5] Building the exe ...
.venv\Scripts\pyinstaller --noconfirm --clean --windowed --name StudyBuddy ^
    --add-data "models;models" ^
    --collect-all mediapipe ^
    --collect-all onnxruntime ^
    viewer.py || goto :failed

echo [5/5] Checking the models load inside the exe ...
start /wait "" "dist\StudyBuddy\StudyBuddy.exe" --selftest
type "dist\StudyBuddy\selftest.txt"

echo.
echo Done! Your app:  dist\StudyBuddy\StudyBuddy.exe
echo Keep the whole StudyBuddy folder together. You can right-click the exe
echo and choose "Send to > Desktop (create shortcut)".
explorer "dist\StudyBuddy"
pause
exit /b 0

:failed
echo.
echo Something went wrong. Scroll up to see the error message.
pause
exit /b 1

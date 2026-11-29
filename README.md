# Study Buddy

A local AI study companion for reading PDFs. It times your reading, quietly writes quick check-up questions with a local LLM while you read, and nudges you when your webcam sees you drifting off to your phone. Everything runs on your own PC: no cloud, no accounts, and webcam frames are never saved.

## Features

- **Reading timer and pace.** Shows one page at a time and tracks how long you spend on each one and your words-per-minute pace. The timer only counts time you're actually focused.
- **Quick reading check-ups.** While you read, a local LLM (through LM Studio) writes 2 short questions for each page in the background, such as "What does X mean?" or "What is Y?". Every 5 pages, a 3-question check-up pops up at your next page turn with no waiting. Each question is checked against the PDF text, and any the model made up are thrown away.
- **Distraction alerts.** With the webcam on, it notices when you're using your phone, looking away for a while, or away from your desk. You get a banner and a beep, plus a Windows notification if the window isn't in front.
- **Session logs.** Pages read, time per page, pace, check-up scores and distractions are saved as JSON in a `sessions` folder.

## How it works

| Part | What it uses | Runs on |
|---|---|---|
| PDF viewer, timer | PySide6 (Qt), PyMuPDF | CPU |
| Check-up questions | Qwen3.5 4B in LM Studio (OpenAI-compatible local server) | GPU, ~3.4 GB VRAM |
| Face, head angle, eyes | MediaPipe Face Landmarker | CPU |
| Phone detection | YOLO26n, exported to ONNX, run with onnxruntime | CPU |

The vision models run on the CPU, so the GPU is left free for the LLM.

## Requirements

- Windows 10 or 11 (64-bit)
- [LM Studio](https://lmstudio.ai/download) for the check-up questions. The viewer, timer and webcam work without it.
- A webcam for distraction alerts (optional)
- [Anaconda](https://www.anaconda.com/download) or any Python 3.10+, but only if you're building the exe yourself

## Setup

### 1. Set up LM Studio

1. Install LM Studio (not "Bionic", which is a separate app).
2. In **Model Search**, download **Qwen3.5 4B** (Q4_K_M).
3. Go to **Model Server**, click **Load Model** and pick Qwen3.5 4B. Max GPU Offload is fine, and a context length of 8192 is enough.
4. Switch **Status** to **Running**. It should say it's reachable at `http://127.0.0.1:1234`.

The app expects the model id `qwen3.5-4b`, which is shown next to the loaded model. If you use a different model, change `MODEL` at the top of `quiz_generator.py`.

### 2. Build the app

1. Open **Anaconda Prompt** from the Start menu.
2. Go to the project folder and run the build script:
   ```bat
   cd /d C:\path\to\study_buddy
   build_exe.bat
   ```
3. The first build takes 5 to 10 minutes. It creates a clean `.venv`, installs the libraries, downloads the MediaPipe face model, builds the exe, and runs a self-test that both vision models load.
4. When it finishes, the app is at `dist\StudyBuddy\StudyBuddy.exe`. Check `dist\StudyBuddy\selftest.txt`: it should end with `All good. The app is ready.`

Keep the whole `dist\StudyBuddy` folder together, because the exe needs the `_internal` folder next to it. To use it on another PC, zip the folder and copy it over. The other PC doesn't need Python.

### Run from source (no exe)

```bat
pip install -r requirements.txt
python viewer.py
```

You'll need `models\face_landmarker.task` for the webcam part. `build_exe.bat` downloads it, or you can get it [from Google](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task).

## Using it

Each study session: start LM Studio, load the model and switch the server on, then open Study Buddy.

| Control | What it does |
|---|---|
| **Open PDF** (Ctrl+O) | Pick your reading |
| **◀ Prev / Next ▶** (arrow keys, Page Up/Down) | Turn pages |
| **Quiz me** | Check-up on the pages you've read so far. It pops up as soon as questions are ready. |
| **Webcam** | Turn distraction detection on or off. Look at the page for the first 5 seconds while it calibrates. |
| **Recalibrate** | Use after moving your chair, laptop or webcam |
| **Preview** | Small camera view with the numbers behind each decision (head turn, tilt, eyes, phone) |

The status bar shows time on the current page, your pace, pages read, distractions, how many questions are ready, and why the timer is paused, if it is.

A page counts as read after 3 seconds on it. Flipping past a page doesn't count.

## Tuning

| Setting | File | Default |
|---|---|---|
| `MODEL`, `LMSTUDIO_URL` | `quiz_generator.py` | `qwen3.5-4b`, `http://localhost:1234/v1` |
| `QUIZ_EVERY_PAGES`, `QUESTIONS_PER_QUIZ`, `QUESTIONS_PER_PAGE` | `viewer.py` | 5, 3, 2 |
| `YAW_LIMIT`, `PITCH_LIMIT` (how far you can turn or tilt your head) | `attention_detector.py` (`FocusTracker`) | 35°, 30° |
| `PHONE_WINDOW` / `PHONE_SHARE`, `LOOK_AWAY_WINDOW` / `LOOK_AWAY_SHARE` | `attention_detector.py` (`FocusTracker`) | 4 s / 60%, 10 s / 80% |

If it flags you while you're reading, turn on **Preview** to see the numbers. You can then raise the limits, or lengthen the windows, which makes it more forgiving. Rebuild the exe after changing any `.py` file. The second build is much faster.

## Project structure

```
study_buddy/
├── viewer.py              The app window: start here
├── session_log.py         Page timing and pace math
├── quiz_generator.py      Talks to LM Studio, checks questions against the PDF
├── quiz_dialog.py         Check-up popup and the background question writer
├── attention_detector.py  Webcam: face, head angle, eyes, phone, focus states
├── models/
│   └── yolo26n.onnx       Phone detector (the face model is downloaded at build time)
├── build_exe.bat          One-click Windows build
└── requirements.txt
```

## Troubleshooting

| Problem | Fix |
|---|---|
| "Can't reach LM Studio" | The LM Studio server is off. Switch Status to Running on the Model Server page. |
| "None of the model's questions matched the text" | The model paraphrased instead of quoting the page. It retries on its own. A bigger model (e.g. Qwen3.5 9B) helps. |
| No questions for some pages | Pages with fewer than 40 words, or scanned pages, are skipped because there's no real text to ask about. |
| Windows "protected your PC" warning | The exe isn't signed. Click **More info → Run anyway**. |
| App won't start on another PC, or the webcam errors immediately | Install the Microsoft Visual C++ Redistributable (x64). |
| "Couldn't open the webcam" | Close other apps using the camera (Zoom, Discord, OBS). |
| Too many false distraction alerts | Turn on **Preview**, click **Recalibrate** while looking at the page, and adjust the limits in **Tuning**. |

## Privacy

Webcam frames are processed in memory and discarded. Only event logs (time, page, kind of distraction) are saved, locally in `sessions/`. The PDF text goes only to your own LM Studio server on `localhost`.

## Third-party components

- [MediaPipe](https://github.com/google-ai-edge/mediapipe) Face Landmarker: Apache 2.0
- [Ultralytics YOLO26](https://github.com/ultralytics/ultralytics) (the `yolo26n` weights): AGPL-3.0
- [PyMuPDF](https://github.com/pymupdf/PyMuPDF): AGPL-3.0
- [PySide6 / Qt](https://www.qt.io/qt-for-python): LGPL-3.0
- [ONNX Runtime](https://github.com/microsoft/onnxruntime): MIT
- [Qwen3.5](https://huggingface.co/Qwen), run through [LM Studio](https://lmstudio.ai)

Because of the AGPL components, if you share or publish the app, share its source code under compatible terms.

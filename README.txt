STUDY BUDDY
===========

A PDF reader that times your reading, quizzes you with a local LLM,
and nudges you when you get distracted (webcam).


MAKE THE EXE (once)
-------------------
1. Unzip this folder somewhere, e.g. Documents\study_buddy
2. Open "Anaconda Prompt" from the Start menu
3. Type:
       cd /d C:\path\to\study_buddy
       build_exe.bat
4. Wait 5-10 minutes. At the end it checks both vision models and opens
   the folder with StudyBuddy.exe.

Keep the whole dist\StudyBuddy folder together (the exe needs the files
next to it). Right-click StudyBuddy.exe > Send to > Desktop (create shortcut).

After changing any .py file, run build_exe.bat again (much faster the
second time).


BEFORE USING QUIZZES
--------------------
1. Open LM Studio, load Gemma 4 12B (Q4_K_M)
2. Developer tab > Start server
3. If you have several models, put the model id in MODEL = "..." at the
   top of quiz_generator.py and rebuild.


USING IT
--------
Open PDF         pick your reading
Left / Right     previous / next page
Quiz me          quiz on pages read so far (also automatic every 5 pages)
Webcam           turn on distraction detection
                 -> look at the page for the first 5 seconds (calibration)
Recalibrate      if you move your chair or laptop
Preview          small camera view, to check it can see you

Session logs (pages, pace, quiz scores, distractions) are saved in the
"sessions" folder next to the exe. Webcam frames are never saved.


RUN WITHOUT BUILDING (for development)
--------------------------------------
    pip install -r requirements.txt
    python viewer.py


FILES
-----
viewer.py              the app window (start here)
session_log.py         page timing and pace math
quiz_generator.py      talks to LM Studio, checks questions against the PDF
quiz_dialog.py         the quiz popup
attention_detector.py  webcam: face, head angle, phone, focus states
models\yolo26n.onnx    phone detector (face model is downloaded by build_exe.bat)

"""
viewer.py — Study buddy: the main app.

Run it:
    python viewer.py                 (then click "Open PDF")
    python viewer.py notes.pdf       (opens the file straight away)

Controls:
    Right arrow / Page Down  -> next page
    Left arrow  / Page Up    -> previous page

What it does:
    Step 1  Shows one page at a time and times how long you spend on each.
            Shows your reading pace (words per minute) in the status bar.
            Saves a session log to the "sessions" folder.
    Step 2  While you read, your local LLM quietly writes 2 questions for each page
            in the background. Every 5 pages, a quick 3-question check-up pops up
            at your next page turn, with no waiting. "Quiz me" works any time.
    Step 3  Turn on "Webcam" and it notices when you pick up your phone,
            look away for a while, or leave your desk. The reading timer only
            counts time when you're actually focused on the page.
"""

import sys
import time
from pathlib import Path

import pymupdf  # PyMuPDF: used here only to count words on each page
from PySide6.QtCore import Qt, QTimer, QPointF
from PySide6.QtGui import QAction, QKeySequence, QPixmap
from PySide6.QtPdf import QPdfDocument
from PySide6.QtPdfWidgets import QPdfView
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QFileDialog, QToolBar, QLabel, QMessageBox,
    QWidget, QVBoxLayout, QDockWidget, QSystemTrayIcon, QStyle,
)

from session_log import SessionLog
from quiz_dialog import QuestionBankWorker, QuizDialog
from attention_detector import (
    AttentionDetector, STATE_LABELS, FOCUSED, CALIBRATING, AWAY,
)

# ---------------- where files live ----------------
# When packed into an .exe by PyInstaller, bundled files (the models) are unpacked
# to sys._MEIPASS, and the session logs should go next to the .exe instead.
if getattr(sys, "frozen", False):
    BUNDLE_DIR = Path(sys._MEIPASS)
    APP_DIR = Path(sys.executable).parent
else:
    BUNDLE_DIR = APP_DIR = Path(__file__).parent

MODELS_FOLDER = BUNDLE_DIR / "models"
SESSIONS_FOLDER = APP_DIR / "sessions"

QUIZ_EVERY_PAGES = 5      # check-up after this many newly read pages
QUESTIONS_PER_PAGE = 2    # written in the background for each page you read
MAX_ATTEMPTS = 3          # tries per page before giving up on it
RETRY_AFTER = 20          # seconds to wait before retrying a page that failed
QUESTIONS_PER_QUIZ = 3       # short check-ups, not exams


def count_words_per_page(pdf_path):
    """Return a list where item i is the number of words on page i."""
    with pymupdf.open(pdf_path) as doc:
        return [len(page.get_text().split()) for page in doc]


def format_seconds(seconds):
    minutes, secs = divmod(int(seconds), 60)
    return f"{minutes}:{secs:02d}"


class StudyViewer(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Study buddy")
        self.resize(900, 1000)
        self.session = None          # becomes a SessionLog once a PDF is open

        # Things that can pause the reading timer
        self.app_active = True       # is this window the one you're using?
        self.quiz_open = False       # quiz time isn't reading time
        self.focus_state = FOCUSED   # what the webcam thinks (step 3)
        self.distraction_started = None  # (state, time, page) while distracted

        # Quiz state (step 2)
        self.reset_question_bank()
        self.bank_worker = QuestionBankWorker(QUESTIONS_PER_PAGE)
        self.bank_worker.page_done.connect(self.on_bank_page_done)
        self.bank_worker.page_failed.connect(self.on_bank_page_failed)

        # Webcam (step 3)
        self.detector = AttentionDetector(MODELS_FOLDER)
        self.detector.state_changed.connect(self.on_focus_changed)
        self.detector.alert.connect(self.on_alert)
        self.detector.preview.connect(self.on_preview)
        self.detector.error.connect(self.on_webcam_error)

        self.build_ui()

        # Refresh the status bar once a second.
        self.refresh_timer = QTimer(self)
        self.refresh_timer.timeout.connect(self.update_status)
        self.refresh_timer.start(1000)

        # Pause the reading timer when you switch to another app.
        QApplication.instance().applicationStateChanged.connect(self.on_app_state_changed)

    # ---------- building the window ----------

    def build_ui(self):
        # The PDF view, with a hidden alert banner above it.
        self.document = QPdfDocument(self)
        self.view = QPdfView(self)
        self.view.setDocument(self.document)
        self.view.setPageMode(QPdfView.PageMode.SinglePage)
        self.view.setZoomMode(QPdfView.ZoomMode.FitToWidth)

        self.banner = QLabel()
        self.banner.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.banner.setStyleSheet(
            "background:#c62828; color:white; font-size:15px; font-weight:bold; padding:10px;")
        self.banner.hide()

        central = QWidget()
        layout = QVBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.banner)
        layout.addWidget(self.view)
        self.setCentralWidget(central)

        # The navigator tells us whenever the page changes.
        self.navigator = self.view.pageNavigator()
        self.navigator.currentPageChanged.connect(self.on_page_changed)

        # Toolbar
        toolbar = QToolBar("Main")
        toolbar.setMovable(False)
        self.addToolBar(toolbar)

        def add_action(text, handler, shortcuts=(), checkable=False):
            action = QAction(text, self)
            action.setShortcuts([QKeySequence(s) for s in shortcuts])
            action.setCheckable(checkable)
            action.triggered.connect(handler)
            toolbar.addAction(action)
            return action

        add_action("Open PDF", lambda: self.open_pdf(), [QKeySequence.StandardKey.Open])
        add_action("◀ Prev", self.prev_page, [Qt.Key.Key_Left, Qt.Key.Key_PageUp])
        add_action("Next ▶", self.next_page, [Qt.Key.Key_Right, Qt.Key.Key_PageDown])
        add_action("Quiz me", lambda: self.try_show_quiz(manual=True))
        toolbar.addSeparator()
        self.webcam_action = add_action("Webcam", self.toggle_webcam, checkable=True)
        add_action("Recalibrate", self.detector.recalibrate)
        self.preview_action = add_action("Preview", self.toggle_preview, checkable=True)

        self.page_label = QLabel("  No PDF open")
        toolbar.addWidget(self.page_label)

        # Small camera preview, docked on the right (hidden until you ask for it)
        self.preview_label = QLabel("Camera off")
        self.preview_label.setFixedSize(240, 180)
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_dock = QDockWidget("Camera", self)
        self.preview_dock.setWidget(self.preview_label)
        self.preview_dock.setFeatures(QDockWidget.DockWidgetFeature.NoDockWidgetFeatures)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.preview_dock)
        self.preview_dock.hide()

        # Status bar
        self.focus_label = QLabel("Webcam off")
        self.status_label = QLabel("")
        self.statusBar().addWidget(self.status_label, 1)
        self.statusBar().addPermanentWidget(self.focus_label)

        # Tray icon, for Windows notifications when the window isn't in front
        self.tray = None
        if QSystemTrayIcon.isSystemTrayAvailable():
            icon = self.style().standardIcon(QStyle.StandardPixmap.SP_FileDialogDetailedView)
            self.tray = QSystemTrayIcon(icon, self)
            self.tray.setToolTip("Study buddy")
            self.tray.show()

    # ---------- opening a file ----------

    def open_pdf(self, path=None):
        if not path:
            path, _ = QFileDialog.getOpenFileName(self, "Open PDF", "", "PDF files (*.pdf)")
            if not path:
                return  # user cancelled

        self.save_session()  # save the previous PDF's session first, if any

        self.document.load(path)
        if self.document.status() != QPdfDocument.Status.Ready:
            QMessageBox.warning(self, "Couldn't open", f"Could not open:\n{path}")
            return

        self.session = SessionLog(path, count_words_per_page(path))
        self.reset_question_bank()
        self.setWindowTitle(f"Study buddy — {Path(path).name}")
        self.go_to_page(0)
        self.session.start_page(0)  # in case the page signal didn't fire (already on page 0)
        self.update_pause()
        self.update_status()

    # ---------- page navigation ----------

    def go_to_page(self, page):
        if 0 <= page < self.document.pageCount():
            self.navigator.jump(page, QPointF(), self.navigator.currentZoom())

    def next_page(self):
        self.go_to_page(self.navigator.currentPage() + 1)

    def prev_page(self):
        self.go_to_page(self.navigator.currentPage() - 1)

    def on_page_changed(self, page):
        if self.session and page != self.session.current_page:
            self.session.start_page(page)
            # A page turn is a natural break: show the check-up now if it's due and ready.
            if len(self.new_pages_read()) >= QUIZ_EVERY_PAGES:
                self.try_show_quiz(manual=False)
        self.update_status()

    # ---------- pausing the reading timer ----------

    def pause_reason(self):
        """Why the timer should be paused right now, or None if it should run."""
        if self.quiz_open:
            return "quiz open"
        if not self.app_active:
            return "window not focused"
        if self.detector.running and self.focus_state not in (FOCUSED, CALIBRATING):
            return STATE_LABELS[self.focus_state]
        return None

    def update_pause(self):
        if not self.session:
            return
        if self.pause_reason():
            self.session.pause()
        else:
            self.session.resume()

    def on_app_state_changed(self, state):
        self.app_active = state == Qt.ApplicationState.ApplicationActive
        self.update_pause()
        self.update_status()

    # ---------- webcam (step 3) ----------

    def toggle_webcam(self, on):
        if on:
            self.focus_label.setText("Starting webcam...")
            self.detector.start()
        else:
            self.detector.stop()
            self.end_distraction()
            self.focus_state = FOCUSED
            self.banner.hide()
            self.focus_label.setText("Webcam off")
            self.preview_label.setText("Camera off")
        self.update_pause()
        self.update_status()

    def toggle_preview(self, on):
        self.detector.show_preview = on
        self.preview_dock.setVisible(on)

    def on_focus_changed(self, state):
        previous = self.focus_state
        self.focus_state = state
        self.focus_label.setText(STATE_LABELS[state])

        if state in (FOCUSED, CALIBRATING):
            self.banner.hide()
            self.end_distraction()
        elif previous in (FOCUSED, CALIBRATING):
            self.start_distraction(state)
            if state == AWAY:
                self.show_banner("Timer paused. You're away from the desk.")

        self.update_pause()
        self.update_status()

    def on_alert(self, message):
        self.show_banner(message)
        QApplication.beep()
        # If the window isn't in front, also send a Windows notification.
        if self.tray and (not self.app_active or self.isMinimized()):
            self.tray.showMessage("Study buddy", message, QSystemTrayIcon.MessageIcon.Information, 5000)

    def show_banner(self, message):
        self.banner.setText(message)
        self.banner.show()

    def on_preview(self, image):
        self.preview_label.setPixmap(QPixmap.fromImage(image))

    def on_webcam_error(self, message):
        self.webcam_action.setChecked(False)
        self.toggle_webcam(False)
        QMessageBox.warning(self, "Webcam problem", message)

    def start_distraction(self, state):
        page = self.navigator.currentPage() + 1
        self.distraction_started = (state, time.time(), page)

    def end_distraction(self):
        """Log the distraction that just ended, if there was one."""
        if self.distraction_started and self.session:
            state, started, page = self.distraction_started
            self.session.distractions.append({
                "kind": state,
                "page": page,
                "at": time.strftime("%H:%M:%S", time.localtime(started)),
                "seconds": round(time.time() - started, 1),
            })
        self.distraction_started = None

    # ---------- status bar ----------

    def update_status(self):
        if not self.session:
            return
        page = self.navigator.currentPage()
        total = self.document.pageCount()
        words = self.session.word_counts[page]
        self.page_label.setText(f"  Page {page + 1} / {total}  ({words} words)")

        parts = [f"On this page: {format_seconds(self.session.seconds_on_current_page())}"]

        last = self.session.last_page_wpm()
        if last:
            parts.append(f"Last page: {last:.0f} wpm")

        avg = self.session.average_wpm()
        if avg:
            parts.append(f"Average: {avg:.0f} wpm")

        parts.append(f"Pages read: {len(self.session.pages_read())}")

        if self.detector.running:
            parts.append(f"Distractions: {len(self.session.distractions)}")

        reason = self.pause_reason()
        if reason:
            parts.append(f"⏸ Paused ({reason})")

        bank_status = self.question_bank_status()
        if bank_status:
            parts.append(bank_status)

        self.status_label.setText("   |   ".join(parts))
        self.feed_question_bank()

    # ---------- quizzes (step 2) ----------
    #
    # The question bank: as soon as a page counts as read, it's queued and the
    # model writes a couple of questions for it in the background. A check-up
    # just picks from questions that already exist, so it opens instantly.

    def reset_question_bank(self):
        self.bank = {}              # page -> list of ready questions ([] = nothing to ask)
        self.bank_pending = set()   # pages the model is working on (or queued)
        self.bank_failures = {}     # page -> (time of last failure, attempts so far)
        self.bank_warning = None    # last error, shown in the status bar
        self.quizzed_pages = set()  # pages already covered by a check-up
        self.quiz_requested = False # "Quiz me" clicked before any questions were ready

    def new_pages_read(self):
        """Pages you've read that no check-up has covered yet."""
        return sorted(set(self.session.pages_read()) - self.quizzed_pages)

    def feed_question_bank(self):
        """Queue every read page that doesn't have questions yet."""
        if not self.session:
            return
        now = time.time()
        for page in self.session.pages_read():
            if page in self.bank or page in self.bank_pending:
                continue
            failed_at, attempts = self.bank_failures.get(page, (0, 0))
            if attempts and now - failed_at < RETRY_AFTER:
                continue
            self.bank_pending.add(page)
            self.bank_worker.add_page(self.session.pdf_path, page)

    def on_bank_page_done(self, pdf_path, page, questions):
        if not self.session or pdf_path != self.session.pdf_path:
            return  # left over from a PDF you've since closed
        self.bank_pending.discard(page)
        self.bank_failures.pop(page, None)
        self.bank[page] = questions
        self.bank_warning = None
        if self.quiz_requested:
            self.try_show_quiz(manual=True)
        self.update_status()

    def on_bank_page_failed(self, pdf_path, page, message):
        if not self.session or pdf_path != self.session.pdf_path:
            return
        self.bank_pending.discard(page)
        _, attempts = self.bank_failures.get(page, (0, 0))
        attempts += 1
        self.bank_failures[page] = (time.time(), attempts)
        if attempts >= MAX_ATTEMPTS:
            self.bank[page] = []        # give up on this page
        self.bank_warning = message.splitlines()[0]
        if self.quiz_requested and not self.bank_pending:
            self.quiz_requested = False
            QMessageBox.warning(self, "Couldn't make questions", message)
        self.update_status()

    def question_bank_status(self):
        if self.bank_warning and not self.bank_pending:
            return f"⚠ Quiz maker: {self.bank_warning}"
        ready = sum(len(qs) for qs in self.bank.values())
        text = f"🧠 {ready} questions ready" if ready else ""
        if self.bank_pending:
            text = (text + ", writing more..." if text else "✍ Writing questions...")
        return text

    def pick_questions(self, pages, count):
        """Take up to `count` questions, one per page in turn, newest pages first."""
        per_page = [self.bank[p] for p in sorted(pages, reverse=True) if self.bank.get(p)]
        picked = []
        while len(picked) < count and any(per_page):
            for questions in per_page:
                if questions and len(picked) < count:
                    picked.append(questions.pop(0))   # pop: never ask the same one twice
        return picked

    def try_show_quiz(self, manual):
        if not self.session or self.quiz_open:
            return
        if manual:
            # Count the page you're on as read, and make sure it's queued right away.
            current = self.session.current_page
            if current is not None and current not in self.bank and current not in self.bank_pending:
                self.bank_pending.add(current)
                self.bank_worker.add_page(self.session.pdf_path, current)
            self.feed_question_bank()
        pages = self.new_pages_read()
        if manual and not any(self.bank.get(p) for p in pages):
            # Nothing new ready, so review everything read (plus the current page).
            pages = sorted(set(self.session.pages_read()) | {self.session.current_page} - {None})

        ready = sum(len(self.bank.get(p, [])) for p in pages)
        still_writing = any(p in self.bank_pending for p in pages)

        if not manual:
            # Automatic check-up: wait until there are enough questions,
            # or until the model has finished with every page.
            if ready < QUESTIONS_PER_QUIZ and still_writing:
                return
            if ready == 0:
                self.quizzed_pages.update(pages)   # nothing to ask about these pages
                return
        elif ready == 0:
            if self.bank_pending:
                self.quiz_requested = True        # pop up as soon as the first ones are ready
                self.statusBar().showMessage("Writing your questions, it'll pop up when ready...", 5000)
            else:
                QMessageBox.information(self, "Quiz",
                    self.bank_warning or "No questions yet. Try again in a moment.")
            return

        self.quiz_requested = False
        questions = self.pick_questions(pages, QUESTIONS_PER_QUIZ)
        self.quizzed_pages.update(pages)
        self.show_quiz(questions)

    def show_quiz(self, questions):
        self.quiz_open = True
        self.update_pause()

        dialog = QuizDialog(questions, self)
        dialog.exec()

        self.quiz_open = False
        self.update_pause()
        if dialog.results:
            self.session.quiz_results.append({
                "pages": sorted({q["page"] for q in questions}),
                "score": dialog.score,
                "out_of": len(dialog.results),
                "answers": dialog.results,
            })
        self.update_status()

    # ---------- saving ----------

    def save_session(self):
        if self.session:
            self.end_distraction()
            path = self.session.save(SESSIONS_FOLDER)
            print(f"Session saved to {path}")

    def closeEvent(self, event):
        self.detector.stop()
        self.save_session()
        if self.tray:
            self.tray.hide()
        event.accept()


def run_selftest():
    """
    Quick check that the models load (used by build_exe.bat after building).
    Writes the result to selftest.txt next to the app.
    """
    import numpy as np
    lines = []
    try:
        from attention_detector import PhoneDetector, make_face_landmarker
        blank = np.zeros((480, 640, 3), np.uint8)
        PhoneDetector(MODELS_FOLDER / "yolo26n.onnx").phone_score(blank)
        lines.append("OK   phone model (YOLO26n)")
        mp, landmarker = make_face_landmarker(MODELS_FOLDER / "face_landmarker.task")
        landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=blank), 1)
        landmarker.close()
        lines.append("OK   face model (MediaPipe)")
        lines.append("All good. The app is ready.")
    except Exception as e:
        lines.append(f"FAIL {type(e).__name__}: {e}")
    report = "\n".join(lines)
    print(report)
    (APP_DIR / "selftest.txt").write_text(report + "\n", encoding="utf-8")


def main():
    if "--selftest" in sys.argv:
        run_selftest()
        return
    app = QApplication(sys.argv)
    app.setApplicationName("Study buddy")
    window = StudyViewer()
    window.show()
    if len(sys.argv) > 1:
        window.open_pdf(sys.argv[1])
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

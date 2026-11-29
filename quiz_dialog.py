"""
quiz_dialog.py — the quiz window, plus the background worker that writes questions.

Waiting for the model to write a whole quiz takes too long, so instead the
QuestionBankWorker writes a couple of questions for each page as soon as you've
read it, one page at a time, while you keep reading. When a check-up is due,
the questions are already there.
"""

import queue
import threading

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QRadioButton, QButtonGroup, QPushButton,
)

from quiz_generator import generate_quiz, QuizError, NothingToQuiz


class QuestionBankWorker(QObject):
    """Writes questions for one page at a time on a background thread."""
    page_done = Signal(str, int, list)    # pdf path, page, questions (empty if nothing to ask)
    page_failed = Signal(str, int, str)   # pdf path, page, error message

    def __init__(self, questions_per_page=2):
        super().__init__()
        self.questions_per_page = questions_per_page
        self.jobs = queue.Queue()
        # daemon=True: don't keep the app alive if you close it mid-question
        threading.Thread(target=self._loop, daemon=True).start()

    def add_page(self, pdf_path, page):
        self.jobs.put((pdf_path, page))

    def _loop(self):
        while True:
            pdf_path, page = self.jobs.get()
            try:
                questions = generate_quiz(pdf_path, [page], self.questions_per_page,
                                          verbose=False, extra=1)
                self.page_done.emit(pdf_path, page, questions)
            except NothingToQuiz:
                self.page_done.emit(pdf_path, page, [])
            except QuizError as e:
                self.page_failed.emit(pdf_path, page, str(e))
            except Exception as e:  # anything unexpected, so the app doesn't crash silently
                self.page_failed.emit(pdf_path, page, f"Something went wrong: {e}")


class QuizDialog(QDialog):
    """Shows one question at a time: pick an answer, check it, see the explanation."""

    def __init__(self, questions, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Quick check")
        self.setMinimumWidth(520)
        self.questions = questions
        self.index = 0
        self.results = []   # one dict per answered question

        layout = QVBoxLayout(self)

        self.progress_label = QLabel()
        layout.addWidget(self.progress_label)

        self.question_label = QLabel()
        self.question_label.setWordWrap(True)
        self.question_label.setStyleSheet("font-size: 15px; font-weight: bold;")
        layout.addWidget(self.question_label)

        self.choice_group = QButtonGroup(self)
        self.choice_buttons = []
        for i in range(4):
            button = QRadioButton()
            self.choice_group.addButton(button, i)
            self.choice_buttons.append(button)
            layout.addWidget(button)

        self.feedback_label = QLabel()
        self.feedback_label.setWordWrap(True)
        layout.addWidget(self.feedback_label)

        buttons = QHBoxLayout()
        buttons.addStretch()
        self.check_button = QPushButton("Check")
        self.check_button.clicked.connect(self.check_answer)
        self.next_button = QPushButton("Next")
        self.next_button.clicked.connect(self.next_question)
        buttons.addWidget(self.check_button)
        buttons.addWidget(self.next_button)
        layout.addLayout(buttons)

        self.show_question()

    @property
    def score(self):
        return sum(r["correct"] for r in self.results)

    def show_question(self):
        q = self.questions[self.index]
        self.progress_label.setText(f"Question {self.index + 1} of {len(self.questions)}")
        self.question_label.setText(q["question"])

        # Clear the old selection (exclusive mode has to be off to un-check).
        self.choice_group.setExclusive(False)
        for button, letter, choice in zip(self.choice_buttons, "ABCD", q["choices"]):
            button.setChecked(False)
            button.setEnabled(True)
            button.setText(f"{letter})  {choice}")
        self.choice_group.setExclusive(True)

        self.feedback_label.setText("")
        self.check_button.show()
        self.next_button.hide()

    def check_answer(self):
        picked = self.choice_group.checkedId()
        if picked == -1:
            self.feedback_label.setText("Pick an answer first.")
            return

        q = self.questions[self.index]
        correct = picked == q["answer_index"]
        self.results.append({"page": q["page"], "question": q["question"], "correct": correct})

        if correct:
            verdict = "✅ Yep!"
        else:
            verdict = f"❌ Not quite, it's {'ABCD'[q['answer_index']]}."
        self.feedback_label.setText(f"{verdict}\n{q['explanation']}\n(See page {q['page']})")

        for button in self.choice_buttons:
            button.setEnabled(False)
        self.check_button.hide()
        last = self.index == len(self.questions) - 1
        self.next_button.setText("See score" if last else "Next")
        self.next_button.show()
        self.next_button.setFocus()

    def next_question(self):
        if self.index < len(self.questions) - 1:
            self.index += 1
            self.show_question()
        elif self.next_button.text() == "Close":
            self.accept()
        else:
            self.show_score()

    def show_score(self):
        self.progress_label.setText("Check-up done")
        self.question_label.setText(f"{self.score} / {len(self.questions)}")
        for button in self.choice_buttons:
            button.hide()
        missed = sorted({r["page"] for r in self.results if not r["correct"]})
        if missed:
            pages = ", ".join(str(p) for p in missed)
            self.feedback_label.setText(f"Might be worth a quick look back at page {pages}.")
        else:
            self.feedback_label.setText("You're clearly reading. Keep going!")
        self.next_button.setText("Close")

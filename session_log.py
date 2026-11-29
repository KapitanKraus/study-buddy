"""
session_log.py — keeps track of how long you spend on each page.

This file has no GUI code, so you can test it on its own.
The viewer (viewer.py) tells it when you change pages or switch away,
and it does the timing and the math.
"""

import json
import time
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path

# A page you flip past in under this many seconds doesn't count as "read".
MIN_SECONDS_TO_COUNT = 3


@dataclass
class PageVisit:
    """One stretch of time spent on one page."""
    page: int          # 0-based page number
    words: int         # how many words are on that page
    started_at: str    # wall-clock time you landed on the page
    seconds: float     # focused seconds spent there (paused time not included)


class SessionLog:
    def __init__(self, pdf_path, word_counts, clock=time.monotonic):
        self.pdf_path = str(pdf_path)
        self.word_counts = word_counts      # list: word_counts[page] = number of words
        self.clock = clock                  # swappable so tests can fake time
        self.session_started = datetime.now()

        self.visits: list[PageVisit] = []
        self.quiz_results = []              # filled in by the viewer after each quiz
        self.distractions = []              # filled in by the viewer from the webcam (step 3)
        self.current_page = None
        self.paused = False

        self._seconds_so_far = 0.0          # focused time banked on the current page
        self._running_since = None          # clock value when the timer last (re)started
        self._page_started_at = ""

    # ---------- things the viewer calls ----------

    def start_page(self, page):
        """Call this whenever the reader lands on a new page."""
        self._finish_current_page()
        self.current_page = page
        self._seconds_so_far = 0.0
        self._page_started_at = datetime.now().isoformat(timespec="seconds")
        self._running_since = None if self.paused else self.clock()

    def pause(self):
        """Stop the timer, e.g. when the window loses focus."""
        if self.paused:
            return
        self._bank_running_time()
        self.paused = True

    def resume(self):
        """Start the timer again."""
        if not self.paused:
            return
        self.paused = False
        if self.current_page is not None:
            self._running_since = self.clock()

    # ---------- numbers for the status bar ----------

    def seconds_on_current_page(self):
        seconds = self._seconds_so_far
        if self._running_since is not None:
            seconds += self.clock() - self._running_since
        return seconds

    def seconds_per_page(self):
        """Total focused seconds per page, adding up revisits. Includes the current page."""
        totals = {}
        for visit in self.visits:
            totals[visit.page] = totals.get(visit.page, 0) + visit.seconds
        if self.current_page is not None:
            totals[self.current_page] = (
                totals.get(self.current_page, 0) + self.seconds_on_current_page()
            )
        return totals

    def pages_read(self):
        """Pages you spent at least MIN_SECONDS_TO_COUNT on. The quiz step will use this."""
        return sorted(
            page for page, secs in self.seconds_per_page().items()
            if secs >= MIN_SECONDS_TO_COUNT
        )

    def average_wpm(self):
        """Words per minute over the pages you've read (pages with no text are skipped)."""
        totals = self.seconds_per_page()
        words = 0
        seconds = 0.0
        for page in self.pages_read():
            if self.word_counts[page] > 0:
                words += self.word_counts[page]
                seconds += totals[page]
        if seconds == 0:
            return None
        return words / (seconds / 60)

    def last_page_wpm(self):
        """Pace on the most recent page you finished and actually read."""
        for visit in reversed(self.visits):
            if visit.seconds >= MIN_SECONDS_TO_COUNT and visit.words > 0:
                return visit.words / (visit.seconds / 60)
        return None

    # ---------- saving ----------

    def save(self, folder):
        """Write the session to a JSON file and return its path."""
        self._finish_current_page()
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        filename = self.session_started.strftime("session_%Y%m%d_%H%M%S.json")
        path = folder / filename

        data = {
            "pdf": self.pdf_path,
            "started": self.session_started.isoformat(timespec="seconds"),
            "saved": datetime.now().isoformat(timespec="seconds"),
            "pages_read": self.pages_read(),
            "average_wpm": round(self.average_wpm() or 0, 1),
            "visits": [asdict(v) for v in self.visits],
            "quizzes": self.quiz_results,
            "distractions": self.distractions,
        }
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return path

    # ---------- internal helpers ----------

    def _bank_running_time(self):
        if self._running_since is not None:
            self._seconds_so_far += self.clock() - self._running_since
            self._running_since = None

    def _finish_current_page(self):
        """Close off the current page and record it as a visit."""
        if self.current_page is None:
            return
        self._bank_running_time()
        if self._seconds_so_far >= 0.5:  # skip instant flip-pasts to keep the log clean
            self.visits.append(PageVisit(
                page=self.current_page,
                words=self.word_counts[self.current_page],
                started_at=self._page_started_at,
                seconds=round(self._seconds_so_far, 1),
            ))
        self.current_page = None
        self._seconds_so_far = 0.0

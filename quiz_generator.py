"""
quiz_generator.py — Study buddy, step 2: quick reading checks.

These aren't exams. They're short check-ups ("What does X mean?", "What is Y?")
that someone who actually read the pages can answer easily.

It sends the text of your read pages to LM Studio's local server and asks for
simple multiple-choice questions in a fixed JSON format. Then it double-checks
every question against the PDF and throws away any the model made up.

You can test it on its own, without the viewer:
    python quiz_generator.py sessions/session_20261128_132851.json

Before running:
    1. Open LM Studio and load a model.
    2. Go to the Developer tab and start the server (default: http://localhost:1234).
"""

import argparse
import json
import random
import re
from difflib import SequenceMatcher

import pymupdf
import requests

# ---------------- settings ----------------

LMSTUDIO_URL = "http://localhost:1234/v1"

# The model id as shown in LM Studio (next to "llm" under Loaded Models).
# Set to None to use the first model the server lists.
MODEL = "qwen3.5-4b"

MAX_CHARS = 12000        # about 3,000 tokens of reading text per quiz
REQUEST_TIMEOUT = 300    # seconds to wait for the model to answer
QUOTE_MATCH_NEEDED = 0.8 # how much of the model's quote must really be on the page

# The exact shape we want back. LM Studio forces the model to follow this.
QUIZ_SCHEMA = {
    "type": "object",
    "properties": {
        "questions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "question": {"type": "string"},
                    "choices": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 4,
                        "maxItems": 4,
                    },
                    "answer_index": {"type": "integer", "minimum": 0, "maximum": 3},
                    "explanation": {"type": "string"},
                    "page": {"type": "integer"},
                    "source_quote": {"type": "string"},
                },
                "required": ["question", "choices", "answer_index",
                             "explanation", "page", "source_quote"],
            },
        }
    },
    "required": ["questions"],
}

SYSTEM_PROMPT = (
    "You are a friendly study buddy. You write short, simple check-up questions "
    "that confirm a student actually read the material. You only use facts stated "
    "in the reading you are given, never outside knowledge."
)

# Shown to the model so it knows the exact format, even on servers that don't
# enforce the schema.
FORMAT_EXAMPLE = (
    '{"questions": [{"question": "...", "choices": ["...", "...", "...", "..."], '
    '"answer_index": 0, "explanation": "...", "page": 1, "source_quote": "..."}]}'
)


MIN_WORDS_PER_PAGE = 40   # skip title pages, blank pages and pages that are mostly images


class QuizError(Exception):
    """A problem we can explain to the user in plain words."""


class NothingToQuiz(QuizError):
    """The pages have (almost) no text, so there's nothing to ask about. Not worth retrying."""


# ---------------- 1. get the text ----------------

def get_page_texts(pdf_path, pages):
    """
    Read the text of the given pages (0-based page numbers).
    Returns {page_number_1_based: text}, because humans and the model count from 1.
    """
    texts = {}
    with pymupdf.open(pdf_path) as doc:
        for p in pages:
            if 0 <= p < len(doc):
                text = doc[p].get_text().strip()
                if text:                      # skip blank / image-only pages
                    texts[p + 1] = text
    return texts


def trim_to_budget(page_texts, max_chars=MAX_CHARS):
    """Keep the most recent pages that fit in the model's budget."""
    kept = {}
    used = 0
    for page in sorted(page_texts, reverse=True):     # newest pages first
        text = page_texts[page]
        if used + len(text) > max_chars:
            room = max_chars - used
            if room > 500:                            # worth keeping part of it
                kept[page] = text[:room]
            break
        kept[page] = text
        used += len(text)
    return dict(sorted(kept.items()))


# ---------------- 2. ask the model ----------------

def build_messages(page_texts, num_questions):
    reading = "\n\n".join(f"[Page {page}]\n{text}" for page, text in page_texts.items())
    user_prompt = f"""Write {num_questions} quick check-up questions about the reading below.
They only check that the student actually read it. They are not a hard test.

Good questions are short and simple, like:
- "What does <term> mean?"
- "What is <thing>?"
- "According to the reading, what does <thing> do?"

Rules:
- Ask only about things stated plainly in the text: key terms, definitions, names, main facts.
- Keep each question under 15 words and each choice under 10 words.
- Give exactly 4 choices with exactly one correct answer.
- Wrong choices should be clearly wrong to someone who read the page, but not silly.
- No trick questions, no "all of the above", no exact numbers or dates unless they are the main point.
- Use a different page for each question when you can.
- "answer_index" is the position (0-3) of the correct choice.
- "page" is the number from the [Page N] header where the answer is.
- "source_quote" is one sentence copied word for word from that page that contains the answer.
- "explanation" is one short sentence.

Reply with JSON only, in this format:
{FORMAT_EXAMPLE}

Reading:
{reading}"""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def pick_model():
    if MODEL:
        return MODEL
    try:
        response = requests.get(f"{LMSTUDIO_URL}/models", timeout=10)
        response.raise_for_status()
    except requests.RequestException:
        raise QuizError(
            f"Can't reach LM Studio at {LMSTUDIO_URL}.\n"
            "Open LM Studio, go to the Developer tab and start the server."
        )
    models = [m["id"] for m in response.json().get("data", [])
              if "embed" not in m["id"].lower()]
    if not models:
        raise QuizError("LM Studio is running, but no chat model is available. Load one first.")
    return models[0]


def ask_llm(messages):
    """Send the prompt to LM Studio and return the parsed JSON answer."""
    payload = {
        "model": pick_model(),
        "messages": messages,
        "temperature": 0.3,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "quiz", "strict": True, "schema": QUIZ_SCHEMA},
        },
    }
    try:
        response = requests.post(f"{LMSTUDIO_URL}/chat/completions",
                                 json=payload, timeout=REQUEST_TIMEOUT)
        response.raise_for_status()
    except requests.Timeout:
        raise QuizError("The model took too long. Try a smaller model or fewer pages.")
    except requests.ConnectionError:
        raise QuizError(
            f"Can't reach LM Studio at {LMSTUDIO_URL}.\n"
            "Open LM Studio, load the model and switch the server on."
        )
    except requests.RequestException as e:
        raise QuizError(f"LM Studio returned an error:\n{e}")

    content = response.json()["choices"][0]["message"]["content"]
    return parse_json(content)


def parse_json(text):
    """Turn the model's reply into a dict, even if it wrapped it in extra stuff."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)  # reasoning models
    text = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        raise QuizError("The model's answer wasn't valid JSON. Try again.")


# ---------------- 3. check the questions ----------------

def normalize(text):
    """Lowercase, letters and digits only, single spaces. Makes comparisons forgiving."""
    text = re.sub(r"[^a-z0-9]+", " ", text.lower())
    return text.strip()


def quote_is_on_page(quote, page_text):
    """True if (most of) the quote really appears in the page text."""
    quote, page_text = normalize(quote), normalize(page_text)
    if len(quote) < 15:
        return False                     # too short to prove anything
    if quote in page_text:
        return True
    # Allow small differences (a changed word, broken hyphenation).
    match = SequenceMatcher(None, page_text, quote, autojunk=False).find_longest_match(
        0, len(page_text), 0, len(quote))
    return match.size / len(quote) >= QUOTE_MATCH_NEEDED


def check_question(q, page_texts):
    """Return None if the question is good, or a short reason it was rejected."""
    choices = [c.strip() for c in q.get("choices", [])]
    if not q.get("question", "").strip():
        return "empty question"
    if len(choices) != 4 or len(set(c.lower() for c in choices)) != 4 or not all(choices):
        return "needs 4 different choices"
    if not 0 <= q.get("answer_index", -1) <= 3:
        return "answer_index out of range"
    if q.get("page") not in page_texts:
        return f"page {q.get('page')} wasn't in the reading"
    if not quote_is_on_page(q.get("source_quote", ""), page_texts[q["page"]]):
        return "source quote not found on that page (probably made up)"
    return None


def shuffle_choices(q):
    """Models love putting the answer first. Shuffle so it's not always A."""
    correct = q["choices"][q["answer_index"]]
    choices = q["choices"][:]
    random.shuffle(choices)
    return {**q, "choices": choices, "answer_index": choices.index(correct)}


# ---------------- putting it together ----------------

def generate_quiz(pdf_path, pages, num_questions=5, verbose=True, extra=2):
    """
    Make a quiz from the given pages (0-based page numbers).
    Returns a list of question dicts. Raises QuizError with a friendly message.
    """
    page_texts = {page: text for page, text in get_page_texts(pdf_path, pages).items()
                  if len(text.split()) >= MIN_WORDS_PER_PAGE}
    page_texts = trim_to_budget(page_texts)
    if not page_texts:
        raise NothingToQuiz("Those pages have no text to quiz on (they may be scanned images).")

    # Ask for a few extra, since some may get rejected.
    reply = ask_llm(build_messages(page_texts, num_questions + extra))

    good = []
    for q in reply.get("questions", []):
        reason = check_question(q, page_texts)
        if reason:
            if verbose:
                print(f"  Dropped a question: {reason}")
        else:
            good.append(shuffle_choices(q))

    if not good:
        raise QuizError("None of the model's questions matched the text. "
                        "Try again, or use a stronger model.")
    return good[:num_questions]


# ---------------- run in the terminal ----------------

def run_terminal_quiz(questions):
    score = 0
    for i, q in enumerate(questions, 1):
        print(f"\nQ{i}. {q['question']}")
        for letter, choice in zip("ABCD", q["choices"]):
            print(f"   {letter}) {choice}")
        answer = ""
        while answer not in ("A", "B", "C", "D"):
            answer = input("Your answer (A-D): ").strip().upper()
        correct_letter = "ABCD"[q["answer_index"]]
        if answer == correct_letter:
            score += 1
            print("Correct!")
        else:
            print(f"Not quite, it's {correct_letter}.")
        print(f"   {q['explanation']}  (page {q['page']})")
    print(f"\nScore: {score} / {len(questions)}")


def main():
    parser = argparse.ArgumentParser(description="Quiz yourself on a saved reading session.")
    parser.add_argument("session_file", help="a JSON file from the sessions folder")
    parser.add_argument("--num", type=int, default=5, help="number of questions")
    args = parser.parse_args()

    with open(args.session_file, encoding="utf-8") as f:
        session = json.load(f)

    if not session["pages_read"]:
        print("No pages were read in that session.")
        return

    print(f"Writing a quiz on {len(session['pages_read'])} pages... (this can take a minute)")
    try:
        questions = generate_quiz(session["pdf"], session["pages_read"], args.num)
    except QuizError as e:
        print(f"\n{e}")
        return
    run_terminal_quiz(questions)


if __name__ == "__main__":
    main()

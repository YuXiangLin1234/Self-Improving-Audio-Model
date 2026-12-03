"""Prompts used to generate training data and answer benchmark questions."""

# TODO: Add one constraint and check how it changes the generated sentences.
SPEECH_REQUIREMENT = ""
SPEECH = (
    "Write {n} short English sentences that sound natural when read aloud. "
    "Use 4 to 15 words per sentence. "
    f"{SPEECH_REQUIREMENT}\n"
    "Return only a JSON list of strings."
)

AUDIO = (
    "Write {n} descriptions of different environmental sounds. "
    "Use clearly audible sound events that fit into a short clip. "
    "Return only a JSON list of strings."
)

# TODO: Try asking for a question type that rarely appears in your baseline.
QUESTION_REQUIREMENT = ""
QUESTIONS = (
    "Listen to this audio clip and write {n} multiple-choice questions about what is audible. "
    "Give exactly four distinct options and exactly one correct answer per question. "
    f"{QUESTION_REQUIREMENT}\n"
    "Return only a JSON list in this format: "
    '[{{"question": "...", "options": ["...", "...", "...", "..."], "answer_index": 0}}]. '
    "The answer index is zero-based."
)

# Each answer here counts toward an SFT pseudo-label.
VOTE = (
    "Listen to the audio and answer the question.\n"
    "Question: {question}\n{options}\n"
    "Return only the option letter."
)

# This prompt is used only on the benchmark questions.
EVALUATION = (
    "Listen to the audio and answer the question.\n"
    "Question: {question}\n{options}\n"
    "Return only the option letter."
)

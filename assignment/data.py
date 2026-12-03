import re
from collections import Counter, defaultdict
from contextlib import closing
from types import SimpleNamespace

from crossfeed.asr import extract_audex_transcript, word_error_rate
from crossfeed.audex.pipeline import clean_pool_text, clean_questions, engine, generate
from crossfeed.mcq import LETTERS, render_options
from crossfeed.prompts import ASR_PROMPT
from crossfeed.utils import first_json, read_jsonl, seed_for, write_json, write_jsonl


CHOICES = LETTERS[:4]
INSTRUCTIONS_PER_REQUEST = 8


def prepare(output_dir, base_model, settings, prompts, seed, sampling):
    """Generate audio, write SFT examples and pick DPO pairs."""
    summary_path = output_dir / "summary.json"
    if summary_path.is_file():
        return

    instructions_path = output_dir / "instructions.jsonl"
    if instructions_path.is_file():
        instructions = read_jsonl(instructions_path)
    else:
        with closing(engine(base_model)) as model:
            instructions = write_instructions(output_dir, model, settings, prompts, seed, sampling["instructions"])

    synthesis = SimpleNamespace(
        tta_cfg=3.0, tts_cfg=1.0, gen_batch_size=settings["generation_batch_size"],
        decode_batch_size=settings["decode_batch_size"],
    )
    clips = generate(output_dir, instructions, "clips.jsonl", base_model, settings["candidates"], synthesis,
                     sampling={"speech": sampling["training_tts"], "audio": sampling["training_tta"]})
    if {clip["task"] for clip in clips} != {"audio", "speech"}:
        raise ValueError(f"Expected both audio and speech clips. Inspect {output_dir / 'tokens'}.")

    with closing(engine(base_model)) as model:
        speech_scores = score_speech(model, clips, seed, sampling["asr"], settings["asr_batch_size"])
        pairs = preference_pairs(speech_scores)
        write_jsonl(output_dir / "speech_scores.jsonl", speech_scores)
        write_jsonl(output_dir / "dpo_pairs.jsonl", pairs)

        question_attempts, examples = make_sft_examples(model, clips, prompts, settings, seed, sampling)
        write_jsonl(output_dir / "qa_attempts.jsonl", question_attempts)
        write_jsonl(output_dir / "sft_examples.jsonl", examples)

    summary = {
        "instructions": dict(Counter(row["task"] for row in instructions)),
        "clips": dict(Counter(clip["task"] for clip in clips)),
        "proposed_questions": sum(len(clip["questions"]) for clip in question_attempts),
        "accepted_questions": dict(Counter(row["task"] for row in examples)),
        "speech_candidates_with_transcript": sum(bool(row["asr_hyp"]) for row in speech_scores),
        "speech_candidates_with_zero_wer": sum(row["asr_wer"] == 0 for row in speech_scores),
        "preference_pairs": len(pairs),
    }
    print(f"[assignment] data summary: {summary}", flush=True)
    if not examples or not pairs:
        raise ValueError(f"Need SFT examples and DPO pairs. Inspect {output_dir / 'qa_attempts.jsonl'} "
                         f"and {output_dir / 'speech_scores.jsonl'}.")
    write_json(summary_path, summary)


def read_answer_list(answer):
    try:
        value = first_json(answer)
    except ValueError:
        return []
    return value if isinstance(value, list) else []


def write_instructions(output_dir, model, settings, prompts, seed, sampling):
    instructions = []
    attempts = []
    for task in ("speech", "audio"):
        if task == "speech":
            target = settings["speech_sentences"]
            text_field = "text"
            word_limits = {"min_words": 4, "max_words": 15}
        else:
            target = settings["audio_descriptions"]
            text_field = "caption"
            word_limits = None

        texts = []
        seen = set()
        request_limit = 3 * ((target + INSTRUCTIONS_PER_REQUEST - 1) // INSTRUCTIONS_PER_REQUEST)
        sent = 0
        while len(texts) < target and sent < request_limit:
            remaining = target - len(texts)
            requests_needed = (remaining + INSTRUCTIONS_PER_REQUEST - 1) // INSTRUCTIONS_PER_REQUEST
            batch_size = min(settings["instruction_batch_size"], requests_needed, request_limit - sent)
            requests = []
            for offset in range(batch_size):
                count = min(INSTRUCTIONS_PER_REQUEST, remaining - offset * INSTRUCTIONS_PER_REQUEST)
                requests.append({
                    "prompt": prompts[task].format(n=count),
                    "max_tokens": 512,
                    "seed": seed_for(seed, task, sent + offset),
                    **sampling,
                })
            for answers in model.answers(requests):
                raw = answers[0]
                attempts.append({"task": task, "raw": raw})
                for value in read_answer_list(raw):
                    text = clean_pool_text(value, task, word_limits)
                    if text and text.casefold() not in seen:
                        seen.add(text.casefold())
                        texts.append(text)
            sent += len(requests)

        log = output_dir / "instruction_attempts.jsonl"
        write_jsonl(log, attempts)
        if len(texts) < target:
            raise ValueError(f"Only {len(texts)}/{target} usable {task} instructions. Inspect {log}.")

        for index, text in enumerate(texts[:target]):
            scene = f"{task}_{index:04d}"
            instructions.append({"id": scene, "scene": scene, "task": task, text_field: text})

    write_jsonl(output_dir / "instructions.jsonl", instructions)
    return instructions


def score_speech(model, clips, seed, sampling, batch_size):
    """Transcribe each speech candidate and compare it with its target sentence."""
    speech_clips = [clip for clip in clips if clip["task"] == "speech"]
    scores = []
    for start in range(0, len(speech_clips), batch_size):
        batch = speech_clips[start:start + batch_size]
        requests = [
            {
                "wav": clip["wav"],
                "prompt": ASR_PROMPT,
                "max_tokens": 128,
                "seed": seed_for(seed, "asr", clip["clip_id"]),
                **sampling,
            }
            for clip in batch
        ]
        for clip, answers in zip(batch, model.answers(requests)):
            raw = answers[0].strip()
            transcript = extract_audex_transcript(raw)
            wer = word_error_rate(clip["text"], transcript)
            scores.append({**clip, "asr_hyp": transcript, "asr_wer": wer, "asr_raw": raw})

    return scores


def preference_pairs(scores):
    """Pick one lower-WER / higher-WER pair per target sentence."""
    by_sentence = defaultdict(list)
    for clip in scores:
        by_sentence[clip["inst_id"]].append(clip)

    pairs = []
    for candidates in by_sentence.values():
        # min and max keep the first item on a tie, so put earlier clips first.
        candidates.sort(key=lambda clip: clip["k"])
        chosen = min(candidates, key=lambda clip: clip["asr_wer"])
        rejected = max(candidates, key=lambda clip: clip["asr_wer"])
        if chosen["asr_wer"] == rejected["asr_wer"]:
            continue

        pairs.append({
            "scene": chosen["scene"],
            "text": chosen["text"],
            "chosen": chosen["tokens"],
            "rejected": rejected["tokens"],
            "chosen_clip": chosen["clip_id"],
            "rejected_clip": rejected["clip_id"],
            "chosen_wer": chosen["asr_wer"],
            "rejected_wer": rejected["asr_wer"],
        })

    return pairs


def make_sft_examples(model, clips, prompts, settings, seed, sampling):
    # Use one clip per instruction. The manifest lists successful candidates in order.
    first_clips = {}
    for clip in clips:
        first_clips.setdefault(clip["inst_id"], clip)
    clips = list(first_clips.values())

    attempts = []
    examples = []
    batch_size = settings["question_batch_size"]
    for start in range(0, len(clips), batch_size):
        batch = clips[start:start + batch_size]
        questions = propose_questions(model, batch, prompts["questions"], settings["questions_per_clip"],
                                      seed, sampling["questions"])
        examples.extend(label_questions(model, questions, prompts["vote"], settings, seed, sampling["vote"]))
        attempts.extend(questions)

    return attempts, examples


def propose_questions(model, clips, template, count, seed, sampling):
    prompt = template.format(n=count)
    requests = [
        {
            "wav": clip["wav"],
            "prompt": prompt,
            "max_tokens": 768,
            "seed": seed_for(seed, "questions", clip["clip_id"]),
            **sampling,
        }
        for clip in clips
    ]

    attempts = []
    for clip, answers in zip(clips, model.answers(requests)):
        raw = answers[0]
        attempts.append({
            "clip_id": clip["clip_id"],
            "task": clip["task"],
            "wav": clip["wav"],
            "question_raw": raw,
            "questions": clean_questions(read_answer_list(raw), count),
        })
    return attempts


def label_questions(model, attempts, template, settings, seed, sampling):
    jobs = []
    for clip in attempts:
        clip_id = clip["clip_id"]
        for index, question in enumerate(clip["questions"]):
            question["qid"] = f"{clip_id}_q{index}"
            prompt = template.format(question=question["question"],
                                     options=render_options(question["options"]))
            request = {
                "wav": clip["wav"],
                "prompt": prompt,
                "n": settings["vote_samples"],
                "max_tokens": 12,
                "seed": seed_for(seed, "vote", clip_id, index),
                **sampling,
            }
            jobs.append((clip, question, request))

    examples = []
    batch_size = settings["vote_batch_size"]
    for start in range(0, len(jobs), batch_size):
        batch = jobs[start:start + batch_size]
        replies = model.answers([request for _, _, request in batch])
        for (clip, question, request), answers in zip(batch, replies):
            example = sft_example_from_votes(clip, question, request["prompt"], answers, settings["minimum_votes"])
            if example is not None:
                examples.append(example)
    return examples


def sft_example_from_votes(clip, question, prompt, answers, minimum_votes):
    winner, counts = majority_vote(answers, minimum_votes)
    question.update(votes=counts, raw=answers, winner=winner)
    if winner is None:
        return None

    return {
        "qid": question["qid"],
        "clip_id": clip["clip_id"],
        "wav": clip["wav"],
        "task": clip["task"],
        "question": question["question"],
        "options": question["options"],
        "answer_idx": CHOICES.index(winner),
        "prompt": prompt,
        "answer": winner,
        "votes": counts[winner],
    }


def majority_vote(answers, minimum_votes):
    counts = dict.fromkeys(CHOICES, 0)
    for answer in answers:
        letter = answer.strip().upper()
        if letter in counts:
            counts[letter] += 1
            continue

        # Audex can return the selected option as "(A) option text".
        match = re.match(r"^\(([A-D])\)", letter)
        if match:
            counts[match[1]] += 1

    winner = max(counts, key=counts.get)
    if counts[winner] < minimum_votes:
        return None, counts
    return winner, counts

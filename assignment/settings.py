import math
import tomllib
from pathlib import Path
from string import Formatter

from assignment import prompts
from crossfeed.evaluation.qwen_asr import DEFAULT_BATCH_SIZE as DEFAULT_ASR_BATCH_SIZE


DEFAULT_CONFIG = Path(__file__).with_name("experiment.toml")
LEGACY_BATCH_SETTINGS = {
    "data": {"instruction_batch_size": 1, "generation_batch_size": 16, "decode_batch_size": 16,
             "asr_batch_size": 16, "question_batch_size": 16, "vote_batch_size": 48},
    "sft": {"micro_batch_size": 1, "micro_batch_tokens": 32768},
    "dpo": {"micro_batch_size": 1, "micro_batch_tokens": 32768},
    "evaluation": {"qa_batch_size": 64, "tts_generation_batch_size": 128, "tts_decode_batch_size": 64},
}
SCHEDULERS = ("constant", "constant_with_warmup", "linear", "cosine")
TEXT_SAMPLING = {"temperature": 0.8, "top_p": 0.9, "top_k": 0}
GREEDY = {"temperature": 0.0, "top_p": 1.0, "top_k": 0}
AUDIO_SAMPLING = {"temperature": 1.0, "top_p": 1.0, "top_k": 80}
DATA_SAMPLING = {
    "instructions": TEXT_SAMPLING,
    "questions": TEXT_SAMPLING,
    "vote": TEXT_SAMPLING,
    "asr": GREEDY,
    "training_tts": AUDIO_SAMPLING,
    "training_tta": AUDIO_SAMPLING,
}
EVALUATION_SAMPLING = {
    "benchmark_qa": GREEDY,
    "benchmark_tts": AUDIO_SAMPLING,
}


def require_int(value, name, minimum=1, maximum=math.inf):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be an integer {_bounds(minimum, maximum)}.")


def require_number(value, name, minimum, maximum=math.inf):
    if type(value) not in (int, float) or not math.isfinite(value) or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be a number {_bounds(minimum, maximum)}.")


def _bounds(minimum, maximum):
    if maximum == math.inf:
        return f"at least {minimum}"
    return f"from {minimum} to {maximum}"


def load_sampling(values, legacy_vote_temperature):
    defaults = {**DATA_SAMPLING, **EVALUATION_SAMPLING}
    if not isinstance(values, dict) or values.keys() - defaults.keys():
        raise ValueError("Use the [sampling] sections in assignment/experiment.toml.")
    if legacy_vote_temperature is not None:
        vote = values.get("vote")
        if isinstance(vote, dict) and "temperature" in vote:
            raise ValueError("Set the vote temperature only in [sampling.vote].")
        defaults["vote"] = {**TEXT_SAMPLING, "temperature": legacy_vote_temperature}

    sampling = {}
    for name, base in defaults.items():
        overrides = values.get(name, {})
        field = f"sampling.{name}"
        if not isinstance(overrides, dict) or overrides.keys() - base.keys():
            raise ValueError(f"[{field}] allows only {', '.join(base)}.")
        params = {**base, **overrides}
        require_number(params["temperature"], f"{field}.temperature", 0)
        require_number(params["top_p"], f"{field}.top_p", 0, 1)
        if params["top_p"] == 0:
            raise ValueError(f"{field}.top_p must be greater than 0.")
        require_int(params["top_k"], f"{field}.top_k", 0)
        sampling[name] = params
    return sampling


def sampling_overrides(sampling, defaults):
    return {
        stage: {name: value for name, value in sampling[stage].items() if value != default[name]}
        for stage, default in defaults.items()
        if sampling[stage] != default
    }


def data_run_settings(settings):
    # Preserve the old run_config shape when the new sampling settings use their defaults.
    sampling = settings["sampling"]
    vote_temperature = sampling["vote"]["temperature"]
    defaults = {**DATA_SAMPLING, "vote": {**TEXT_SAMPLING, "temperature": vote_temperature}}
    overrides = sampling_overrides(sampling, defaults)
    data = {**record_batch_settings("data", settings["data"]), "vote_temperature": vote_temperature}
    if overrides:
        data["sampling"] = overrides
    return data


def record_batch_settings(section, values):
    # Old output directories do not record the implicit batch settings.
    return {key: value for key, value in values.items() if LEGACY_BATCH_SETTINGS[section].get(key) != value}


def load_settings(path):
    with path.open("rb") as file:
        settings = tomllib.load(file)

    evaluation = settings.get("evaluation")
    if isinstance(evaluation, dict):
        # Old TOML files used a worker count for the previous ASR backend.
        evaluation.pop("wer_workers", None)
        evaluation.setdefault("asr_batch_size", DEFAULT_ASR_BATCH_SIZE)
    values = settings.pop("sampling", {})
    if isinstance(values, dict):
        values.pop("whisper", None)
    data = settings.get("data")
    legacy_vote_temperature = data.pop("vote_temperature", None) if isinstance(data, dict) else None

    sections = {
        "data": {
            "speech_sentences", "audio_descriptions", "candidates", "questions_per_clip",
            "vote_samples", "minimum_votes",
        },
        "sft": {"learning_rate", "scheduler", "warmup_ratio", "epochs", "batch_size"},
        "dpo": {"learning_rate", "scheduler", "warmup_ratio", "epochs", "batch_size", "beta"},
        "evaluation": {"limit", "asr_batch_size"},
    }
    if set(settings) != sections.keys() | {"seed"}:
        raise ValueError("Use the seed and sections in assignment/experiment.toml.")
    for name, fields in sections.items():
        section = settings[name]
        batch_defaults = LEGACY_BATCH_SETTINGS[name]
        if not isinstance(section, dict) or section.keys() - batch_defaults.keys() != fields:
            raise ValueError(f"[{name}] requires these keys: {', '.join(sorted(fields))}.")
        for key, default in batch_defaults.items():
            section.setdefault(key, default)
            require_int(section[key], f"{name}.{key}")
    require_int(settings["seed"], "seed", 0, 2**31 - 1)
    data = settings["data"]
    for name in ("speech_sentences", "audio_descriptions", "questions_per_clip", "vote_samples"):
        require_int(data[name], f"data.{name}")
    require_int(data["candidates"], "data.candidates", minimum=2)
    samples = data["vote_samples"]
    require_int(data["minimum_votes"], "data.minimum_votes", samples // 2 + 1, samples)
    sampling = load_sampling(values, legacy_vote_temperature)
    if samples > 1 and sampling["vote"]["temperature"] == 0:
        raise ValueError("Use a positive sampling.vote.temperature when vote_samples is greater than 1.")
    settings["sampling"] = sampling

    for name in ("sft", "dpo"):
        training = settings[name]
        require_number(training["learning_rate"], f"{name}.learning_rate", 1e-12)
        require_number(training["warmup_ratio"], f"{name}.warmup_ratio", 0, 1)
        require_int(training["epochs"], f"{name}.epochs")
        require_int(training["batch_size"], f"{name}.batch_size")
        if training["scheduler"] not in SCHEDULERS:
            raise ValueError(f"{name}.scheduler must be one of: {', '.join(SCHEDULERS)}.")

    require_number(settings["dpo"]["beta"], "dpo.beta", 1e-12)
    require_int(evaluation["limit"], "evaluation.limit", minimum=0)
    require_int(evaluation["asr_batch_size"], "evaluation.asr_batch_size")
    return settings


def load_prompts():
    texts = {
        "speech": prompts.SPEECH,
        "audio": prompts.AUDIO,
        "questions": prompts.QUESTIONS,
        "vote": prompts.VOTE,
        "evaluation": prompts.EVALUATION,
    }
    for name, template in texts.items():
        expected = {"question", "options"} if name in ("vote", "evaluation") else {"n"}
        fields = {key for _, key, _, _ in Formatter().parse(template) if key is not None}
        if fields != expected:
            names = ", ".join(f"{{{field}}}" for field in sorted(expected))
            raise ValueError(f"Keep {names} in the {name.upper()} prompt.")
        template.format(n=1, question="Example question", options="(A) Example answer")
    return texts

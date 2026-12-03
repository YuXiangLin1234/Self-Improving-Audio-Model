from pathlib import Path

from assignment.settings import EVALUATION_SAMPLING, record_batch_settings, sampling_overrides
from crossfeed.evaluation.prepare import prepare_benchmarks
from crossfeed.evaluation.qwen_asr import DEFAULT_BATCH_SIZE, model_checkpoint, model_metadata
from crossfeed.evaluation.run_config import checkpoint, evaluation_output, file_identity
from crossfeed.utils import read_json, write_json


UNDERSTANDING = ("mmar", "trea", "mmau")
TTS = ("libritts", "cv3_hard")


def run_evaluation(run, env, out, base, training, tasks, prompt, limit, seed, *,
                   final=None, asr_batch_size=DEFAULT_BATCH_SIZE, sampling=EVALUATION_SAMPLING,
                   qa_batch_size=64, tts_generation_batch_size=128, tts_decode_batch_size=64):
    models = {"base": checkpoint(base, local=True)[1]}
    if final is not None:
        final, models["final"] = checkpoint(final, local=True)
    datasets = {}
    if "understanding" in tasks:
        understanding = final or training / "sft" / "checkpoint-final"
        if final is None:
            models["sft"] = checkpoint(understanding, local=True)[1]
        prepare_benchmarks(run, env, UNDERSTANDING)
        datasets = {name: Path(env["BENCHMARKS"]) / f"{name}.json" for name in UNDERSTANDING}
    if "tts" in tasks:
        generation = final or training / "dpo" / "checkpoint-final"
        if final is None:
            models["dpo"] = checkpoint(generation, local=True)[1]

    config = dict(kind="assignment_evaluation", models=models, limit=limit, seed=seed, tasks=tasks,
                  prompt=prompt if datasets else None,
                  benchmarks={name: file_identity(path) for name, path in datasets.items()})
    overrides = sampling_overrides(sampling, EVALUATION_SAMPLING)
    if "understanding" not in tasks:
        overrides.pop("benchmark_qa", None)
    if "tts" not in tasks:
        overrides.pop("benchmark_tts", None)
    else:
        _, asr_checkpoint = model_checkpoint(env.get("QWEN_ASR_MODEL_PATH"))
        config["asr"] = dict(**model_metadata(asr_batch_size), checkpoint=asr_checkpoint)
    if overrides:
        config["sampling"] = overrides

    batch_settings = {}
    if "understanding" in tasks:
        batch_settings["qa_batch_size"] = qa_batch_size
    if "tts" in tasks:
        batch_settings.update(tts_generation_batch_size=tts_generation_batch_size,
                              tts_decode_batch_size=tts_decode_batch_size)
    if recorded := record_batch_settings("evaluation", batch_settings):
        config["batching"] = recorded

    qa_settings = sampling["benchmark_qa"] if "benchmark_qa" in overrides else {}
    qa_flags = tuple(value for name, setting in qa_settings.items() for value in (f"--{name}", setting))
    tts_flags = tuple(value for name, setting in overrides.get("benchmark_tts", {}).items()
                      for value in (f"--{name}", setting))
    with evaluation_output(out, config):
        metrics = {}
        common = ("--family", "audex", "--limit", limit, "--seed", seed)
        if datasets:
            template = out / "evaluation_prompt.txt"
            template.write_text(prompt, encoding="utf-8")
            for benchmark, dataset in datasets.items():
                metrics[benchmark] = {}
                for label, model in (("before", base), ("after", understanding)):
                    target = out / label / f"{benchmark}.json"
                    summary = target.with_suffix(".summary.json")
                    if not summary.is_file() or not target.is_file():
                        run("crossfeed.evaluation.understanding", "evaluate", *common,
                            "--model", model, "--benchmark", benchmark, "--data", dataset,
                            "--out", target, "--prompt_template", template, "--batch_size", qa_batch_size,
                            *qa_flags)
                    result = read_json(summary)
                    metrics[benchmark][label] = dict(accuracy=result["overall_acc"], n=result["n"])
        if "tts" in tasks:
            for benchmark in TTS:
                metrics[benchmark] = {}
                for label, model in (("before", base), ("after", generation)):
                    target = out / label / benchmark
                    run("crossfeed.evaluation.tts", benchmark, *common, "--model", model,
                        "--out_dir", target, "--libritts_root", env["LIBRITTS_ROOT"], "--cv3_root", env["CV3_ROOT"],
                        "--gen_batch_size", tts_generation_batch_size, "--batch_size", tts_decode_batch_size,
                        "--asr_batch_size", asr_batch_size, *tts_flags)
                    result = read_json(target / "summary.json")
                    metrics[benchmark][label] = {key: result[key] for key in ("corpus_wer", "n", "asr")}
        write_json(out / "summary.json", metrics)
        print(f"[assignment] results: {out / 'summary.json'}", flush=True)

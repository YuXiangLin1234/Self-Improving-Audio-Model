import argparse
import os
import re
from functools import partial
from pathlib import Path

from assignment.settings import DEFAULT_CONFIG, data_run_settings, load_prompts, load_settings, record_batch_settings
from crossfeed._cli import configured_environment, run_module
from crossfeed.evaluation.run_config import checkpoint, check_config, evaluation_output, file_identity
from crossfeed.utils import read_json, write_json


def run_name(value):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", value):
        raise argparse.ArgumentTypeError("Use 1–64 letters, digits, underscores or hyphens.")
    return value


def make_parser():
    parser = argparse.ArgumentParser(description="Run the Crossfeed Audex-2B assignment.")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, description in (
        ("preview", "print the prompts without loading a model"),
        ("prepare", "generate audio and build the training data"),
        ("train", "run SFT followed by DPO on the SFT checkpoint"),
        ("evaluate", "compare the final checkpoint with the base model"),
    ):
        command = commands.add_parser(name, help=description)
        command.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
        if name != "preview":
            command.add_argument("--name", type=run_name, required=True)

    commands.choices["train"].add_argument(
        "--data-from", type=run_name, help="use the training data from another run")
    evaluate = commands.choices["evaluate"]
    evaluate.add_argument("--eval-name", type=run_name, default="default")
    evaluate.add_argument("--task", choices=("understanding", "tts"))
    return parser


def show_prompts(prompts, settings):
    example = {
        "n": 3,
        "question": "Which sound comes first?",
        "options": "(A) A bell\n(B) A dog\n(C) Rain\n(D) Footsteps",
    }
    for name, template in prompts.items():
        print(f"\n[{name}]\n{template.format(**example)}")
    print(f"\n[run]\n{settings}")


def train(run, training_dir, base_model, base_info, data_dir, settings):
    if not (data_dir / "summary.json").is_file():
        raise ValueError(f"Prepare the training data first: {data_dir}")

    data_config = read_json(data_dir / "run_config.json")
    check_config(data_dir, {"base": data_config["base"]}, {"base": base_info})
    data_files = {
        "sft": data_dir / "sft_examples.jsonl",
        "dpo": data_dir / "dpo_pairs.jsonl",
    }
    for path in data_files.values():
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Missing training examples in {path}.")

    config = {
        "kind": "assignment_training",
        "pipeline": "sft_then_dpo",
        "base": base_info,
        "seed": settings["seed"],
        "data": {name: file_identity(path) for name, path in data_files.items()},
        "sft": record_batch_settings("sft", settings["sft"]),
        "dpo": record_batch_settings("dpo", settings["dpo"]),
    }
    with evaluation_output(training_dir, config):
        source_model = base_model
        checkpoints = {}
        for name, mode, flags in (
            ("sft", "understanding", ("--keep_option_order",)),
            ("dpo", "generation", ("--beta", settings["dpo"]["beta"])),
        ):
            params = settings[name]
            run(
                "crossfeed.audex.train",
                "--mode", mode,
                "--model", source_model,
                "--data", data_files[name],
                "--output_dir", training_dir / name,
                "--seed", settings["seed"],
                "--lr", params["learning_rate"],
                "--scheduler", params["scheduler"],
                "--warmup_ratio", params["warmup_ratio"],
                "--epochs", params["epochs"],
                "--effective_batch_size", params["batch_size"],
                "--micro_batch_size", params["micro_batch_size"],
                "--micro_batch_tokens", params["micro_batch_tokens"],
                *flags,
            )
            source_model = training_dir / name / "checkpoint-final"
            checkpoints[name] = str(source_model)
        write_json(training_dir / "summary.json", {**checkpoints, "final": checkpoints["dpo"]})


def run_assignment(args):
    settings = load_settings(args.config)
    prompts = load_prompts()
    if args.command == "preview":
        show_prompts(prompts, settings)
        return

    seed = settings["seed"]
    env = configured_environment()
    env["SEED"] = str(seed)
    runs_dir = Path(env["RUNS"]).resolve() / "assignment"
    run_dir = runs_dir / args.name
    base_path = Path(env["AUDEX_MODEL_ROOT"]) / "checkpoint_folder_full"
    base_model, base_info = checkpoint(base_path, local=True)
    run = partial(run_module, env)

    if args.command == "prepare":
        os.environ.update(env)
        from assignment.data import prepare

        data_dir = run_dir / "data"
        config = {
            "kind": "assignment_data",
            "base": base_info,
            "seed": seed,
            "settings": data_run_settings(settings),
            "prompts": {name: text for name, text in prompts.items() if name != "evaluation"},
        }
        with evaluation_output(data_dir, config):
            prepare(data_dir, base_model, settings["data"], prompts, seed, settings["sampling"])
        return

    training_dir = run_dir / "training"
    if args.command == "train":
        source = args.data_from or args.name
        data_dir = runs_dir / source / "data"
        train(run, training_dir, base_model, base_info, data_dir, settings)
        return

    from assignment.evaluation import run_evaluation

    training_summary = training_dir / "summary.json"
    if not training_summary.is_file():
        raise ValueError(f"Complete training first: {training_dir}")
    trained_base = read_json(training_dir / "run_config.json")["base"]
    check_config(training_dir, {"base": trained_base}, {"base": base_info})

    tasks = [args.task] if args.task else ["understanding", "tts"]
    output_dir = run_dir / "evaluation" / args.eval_name
    evaluation = settings["evaluation"].copy()
    limit = evaluation.pop("limit")
    run_evaluation(run, env, output_dir, base_model, training_dir, tasks,
                   prompts["evaluation"], limit, seed, final=read_json(training_summary).get("final"),
                   sampling=settings["sampling"], **evaluation)


def main():
    parser = make_parser()
    args = parser.parse_args()
    try:
        run_assignment(args)
    except (OSError, ValueError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()

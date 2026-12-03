# Special Project: Self-improving Unified Audio Model

Use Audex-2B to generate its own training data, improve audio understanding with supervised fine-tuning (SFT), and then train speech generation with direct preference optimization (DPO). Evaluate the final checkpoint on both tasks.
## 1. Run the baseline

Run the commands below from the `special_project` directory. 

### Set up the environment

Check that Conda is available with `conda --version`. If your cluster provides a Miniconda module and Conda is missing, run `module load miniconda3`.

```bash
bash scripts/setup_env.sh
```

After installation succeeds, download the assignment models and benchmarks. 

```bash
conda activate ./.envs/crossfeed

bash scripts/download_models.sh assignment
bash scripts/download_data.sh assignment
python -m assignment preview
```

`preview` shows example prompts and resolved settings without loading a model. Use the supplied [experiment settings](assignment/experiment.toml) for your first run. (See [Section 4](#4-design-a-controlled-experiment) for how to modify these settings.)



### Run the pipeline

A run has three stages. Both ways of running below go through the same stages and write to `runs/assignment/<name>/`.

| Stage | What it does | Reads | Writes |
|---|---|---|---|
| `prepare` | Base Audex-2B writes sentences and sound descriptions and generates audio candidates. It then builds the SFT question-answer examples and the DPO preference pairs (Section 2, steps 1–3). This is the slowest stage. | base model | `<name>/data/` |
| `train` | Runs SFT from base Audex-2B on the QA examples, then DPO from the SFT checkpoint on the speech pairs (Section 2, step 4). | `<name>/data/`, or `<other>/data/` with `--data-from <other>` | `<name>/training/` |
| `evaluate` | Compares the final post-DPO checkpoint with base Audex-2B on audio understanding and speech generation (Section 2, step 5). | `<name>/training/` | `<name>/evaluation/<eval-name>/` (default `default`) |

The run name only picks the output folder. It does not change any setting.

- **Finished work is skipped.** If you rerun with the same name and settings, the run picks up where it stopped and reuses completed outputs.
- **A name is tied to its settings.** Each output folder records its settings in `run_config.json`. If you change settings and reuse the name, the command stops with an error instead of overwriting results.

There are two ways to run:

- **Submit to Slurm** runs all three stages in one batch job with the default settings. Use it for the baseline.
- **Run stages one at a time** on an interactive GPU allocation. Use it to debug one stage, change settings with `--config`, or reuse earlier data with `--data-from`.

#### ### Run the full pipeline with Slurm

Copy the Slurm template once and fill in your own `account` and `partition` in `.env.slurm`.

```bash
cp slurm.env.example .env.slurm
```

The job requests one GPU, eight CPU cores, 140 GB of host memory, and up to six hours by default. To override these resources, uncomment and edit `gres`, `cpus_per_task`, `mem`, or `time_limit` in `.env.slurm`. Keep your local `.env.slurm` private and share only the template.

```bash
bash scripts/submit_assignment.sh baseline
```

The job runs `prepare`, `train`, and `evaluate` in order with `assignment/experiment.toml`. If it stops partway, for example at the time limit, resubmit with the same name to continue.

#### Run stages one at a time

Make Conda available in the shell of your GPU allocation, then activate the environment and run each stage with the same name:

```bash
conda activate ./.envs/crossfeed

python -m assignment prepare --name baseline
python -m assignment train --name baseline
python -m assignment evaluate --name baseline
```

Every stage accepts `--config PATH` (default `assignment/experiment.toml`). Pass the same config to every stage of a run. `evaluate` also accepts `--task understanding` or `--task tts` to run only one task.



> Note: `prepare` uses the most compute. Reuse existing data with `--data-from` whenever your change does not touch the data.


## 2. Training and evaluation pipeline
> Note: The following is the baseline setting. Feel free to modify it.
1. **Generate candidates.** The  model generates 500 English sentences and 500 environmental sound descriptions. For each sentence or description, the model samples four audio candidates, resulting in up to 4,000 audio clips.
2. **Prepare training data for audio understanding (SFT).** Take the first successfully generated clip for each instruction and ask the model to generate up to three multiple-choice questions. The model answers each question five times. Keep the question if at least three valid votes agree, and use the majority answer as the pseudo-label. A reply such as `A` or `(A) The bell rings counts` as a vote for A.
3. **Prepare training data for speech generation (DPO).** The base model transcribes the generated speech candidates. For each sentence, select the clip with the lowest word error rate (WER) against the target text as the chosen sample and the clip with the highest WER as the rejected sample.
4. **Train audio understanding and speech generation sequentially.** First, improve audio understanding through supervised fine-tuning (SFT) on the selected audio QA examples. Then, improve speech generation through direct preference optimization (DPO) on the chosen and rejected speech codec tokens, starting from the audio understanding checkpoint. This checkpoint also serves as the frozen DPO reference model. The trainer merges each LoRA adapter into the corresponding model weights when exporting the checkpoint.
5. **Evaluate the final checkpoint.** Compare the final checkpoint with base Audex-2B on both audio understanding and speech generation, using the same samples and evaluation settings.



Both training stages use the same defaults: one epoch, a constant learning rate of `5e-6`, and no warmup.

Batching has three settings, but only `batch_size` affects the result:

- **`batch_size`** is the number of examples per optimizer update: 16 QA examples for SFT and 8 preference pairs for DPO.
- **`micro_batch_size`** (default 4) is the most examples the GPU processes at once. A batch of 16 runs as four passes of 4, and the gradients add up to a single update.
- **`micro_batch_tokens`** (default 8192) is a size budget for long examples. If the longest example's estimated token count times the number of examples in a pass is over this budget, the trainer splits that pass into smaller ones.

Gradients are scaled so that splitting does not change the update. `micro_batch_size` and `micro_batch_tokens` only trade memory for speed. If you run out of GPU memory, lower `micro_batch_size` first.
## 3. Read the results

All outputs from an experiment are saved in `runs/assignment/<run-name>/`, where `<run-name>` is the name specified when running the experiment.
### View evaluation results

For the baseline experiment, run the following command to view the combined evaluation report:

```bash
.envs/crossfeed/bin/python -m json.tool \
  runs/assignment/baseline/evaluation/default/summary.json
```

The report compares the model before and after training on both audio understanding and speech generation. The following table summarizes the benchmarks, the number of evaluation samples per model, and the corresponding evaluation metrics.

| Task | Benchmark | Samples per model | Metrics |
| --- | --- | ---: | --- |
| Audio Understanding | MMAR | 1,000 | Accuracy |
| Audio Understanding | TREA | 600 | Accuracy |
| Audio Understanding | MMAU test-mini | 1,000 | Accuracy |
| Speech Generation | LibriTTS `test-clean` | 4,837 | Corpus WER |
| Speech Generation | CV3-Hard `hard_en` | 64 | Corpus WER |

In the evaluation report:

- `before`: Evaluation results of the base Audex-2B model.
- `after`: Evaluation results of the final checkpoint after both training stages.
- `n`: Number of evaluated samples.

### Inspect intermediate outputs

In addition to the final evaluation results, you can inspect the generated training data, intermediate checkpoints, and detailed evaluation outputs to better understand the behavior of each stage.

All paths in the following table are relative to `runs/assignment/<run-name>/`.

| Path | Description |
| --- | --- |
| `data/summary.json` | Summary of data preparation, including the number of generated audio clips, accepted questions for audio understanding, and preference pairs for speech generation. |
| `data/instructions.jsonl` and `data/clips.jsonl` | Generated text instructions and their corresponding audio candidates. |
| `data/qa_attempts.jsonl` and `data/sft_examples.jsonl` | Proposed questions, raw model answers, voting results, and accepted labels used to train audio understanding. |
| `data/speech_scores.jsonl` and `data/dpo_pairs.jsonl` | Speech transcripts, WER scores for each candidate, and selected preference pairs used to train speech generation. |
| `training/sft/checkpoint-final/` | Model checkpoint after audio understanding training (SFT), which serves as the starting point for speech generation training. |
| `training/dpo/checkpoint-final/` | Final model checkpoint after speech generation training (DPO), used to evaluate both tasks. |
| `evaluation/default/summary.json` | Combined evaluation results before and after training across all five benchmarks. |
| `evaluation/default/before/` and `evaluation/default/after/` | Detailed evaluation outputs for the base model and final checkpoint, including per-benchmark predictions, generated speech, and metric details. |

### Track experiment settings

Each stage records its experiment settings in `run_config.json`. Each training stage also provides a `training_config.json` file containing the number of training samples, optimizer update steps, and training hyperparameters.

By default, evaluation results are saved under `evaluation/default/`. If a custom `--eval-name` is specified, the results are saved under `evaluation/<eval-name>/` instead.
## 4. (Optional) Design a controlled experiment

Start with a complete baseline. Pick one change, state what you expect to happen, and identify an intermediate output to inspect. Keep the benchmark split, sample limit, and other relevant settings fixed.

### Change data generation or labeling

Edit [`assignment/prompts.py`](assignment/prompts.py) or the relevant `[sampling.*]` section in [`assignment/experiment.toml`](assignment/experiment.toml). The prompt file has TODOs for adding a constraint to the reading sentences or requesting a different question type. Preserve the template fields and required output format. Run `python -m assignment preview` in the project environment to check your edits.

| Setting | Stage affected |
| --- | --- |
| `SPEECH`, `AUDIO`, `[sampling.instructions]` | Write reading sentences and environmental sound descriptions |
| `[sampling.training_tts]` and `[sampling.training_tta]` | Synthesize training candidates |
| `QUESTIONS`, `VOTE`, `[sampling.questions]`, `[sampling.vote]` | Write questions and produce the votes used for SFT |
| `[sampling.asr]` | Transcribe speech candidates for WER-based DPO pairing |
| `EVALUATION` and `[sampling.benchmark_qa]` | Answer MMAR, TREA, and MMAU test-mini questions with `temperature = 0.8` by default |
| `[sampling.benchmark_tts]` | Generate speech for LibriTTS and CV3-Hard |

For Audex, `temperature = 0` selects greedy decoding. `top_p` and `top_k` apply when sampling is enabled. `top_p = 1.0` and `top_k = 0` disable their respective filters. Use a positive voting temperature when requesting multiple votes.

After changing data generation or labeling, submit under a fresh run name. Wait for jobs that use the edited files to finish before switching settings again.

```bash
bash scripts/submit_assignment.sh prompt-variant
```

### Change a training hyperparameter

Use the baseline data and modify one setting in `[sft]` or `[dpo]`. For example, copy the baseline TOML and change only the SFT learning rate to `1e-5`. Run these commands from an interactive GPU allocation with the project environment active.

```bash
cp assignment/experiment.toml assignment/lr-variant.toml
# Edit only the SFT learning_rate in assignment/lr-variant.toml.
python -m assignment train --name lr-variant --data-from baseline --config assignment/lr-variant.toml
python -m assignment evaluate --name lr-variant --config assignment/lr-variant.toml
```

### Change evaluation only

Edit `EVALUATION` or the benchmark sampling settings, then evaluate the same final checkpoint under a fresh evaluation name. Use `--task understanding` for MMAR, TREA, and MMAU test-mini or `--task tts` for LibriTTS and CV3-Hard.

```bash
python -m assignment evaluate --name baseline --task understanding --eval-name inference-variant
```

To evaluate an existing checkpoint with Qwen3-ASR after updating the code, run the model download above and then run the command below on a compute node in the project environment. The new evaluation name preserves earlier reports. Use the same ASR model and revision for both runs in a WER comparison.

```bash
python -m assignment evaluate --name baseline --task tts --eval-name qwen-asr
```



## 5. File guide

| File | Responsibility |
| --- | --- |
| [`assignment/experiment.toml`](assignment/experiment.toml) | Configuration file for data generation, training, and evaluation settings, including random seeds, data sizes, training hyperparameters, batch sizes, and sampling parameters. |
| [`assignment/prompts.py`](assignment/prompts.py) | Editable templates for instructions, question generation, voting, and benchmark QA |
| [`assignment/__main__.py`](assignment/__main__.py) | Entry point for `preview`, `prepare`, `train`, and `evaluate` |
| [`assignment/settings.py`](assignment/settings.py) | Loads and validates TOML settings and prompt fields |
| [`assignment/data.py`](assignment/data.py) | Builds synthetic audio, SFT labels, and WER-based DPO pairs |
| [`assignment/evaluation.py`](assignment/evaluation.py) | Runs the before/after benchmarks and writes the combined report |
| [`crossfeed/audex/pipeline.py`](crossfeed/audex/pipeline.py), [`engine.py`](crossfeed/audex/engine.py), and [`codec.py`](crossfeed/audex/codec.py) | Generate Audex tokens and decode them into waveforms |
| [`crossfeed/audex/train.py`](crossfeed/audex/train.py) | Implements LoRA SFT and DPO, gradient accumulation, and checkpoint export |
| [`crossfeed/evaluation/understanding.py`](crossfeed/evaluation/understanding.py), [`tts.py`](crossfeed/evaluation/tts.py), and [`speech.py`](crossfeed/evaluation/speech.py) | Implement audio QA and TTS evaluation, including WER |
| [`crossfeed/evaluation/qwen_asr.py`](crossfeed/evaluation/qwen_asr.py) | Pins and downloads Qwen3-ASR and transcribes batches of audio for WER |
| [`scripts/setup_env.sh`](scripts/setup_env.sh), [`download_models.sh`](scripts/download_models.sh), and [`download_data.sh`](scripts/download_data.sh) | Install dependencies and fetch the models and benchmarks |
| [`slurm.env.example`](slurm.env.example) and [`scripts/submit_assignment.sh`](scripts/submit_assignment.sh) | Provide the template for local Slurm settings and submit named runs |
| [`scripts/run_assignment.sbatch`](scripts/run_assignment.sbatch) | Runs the three stages sequentially on the allocated compute node |

## Reference
### Models 
- Kong et al. **Unified Audio Intelligence Without Regressing on Text Intelligence** (arXiv 2026). The assignment uses Audex-2B.  [Paper](https://arxiv.org/abs/2607.05196) · [Audex-2B model card](https://huggingface.co/nvidia/Nemotron-Labs-Audex-2B) · [Nemotron-Cascade-2-30B-A3B](https://huggingface.co/nvidia/Nemotron-Cascade-2-30B-A3B)


### Self-Improving 
- Lin and Lee. **Crossfeed: Self-Improving Unified Audio Models across Understanding, Judging, and Generation with Zero External Data** (2026). This project is inspired by this paper. [Paper](https://arxiv.org/abs/2611.36734) 

- Wang et al. **Self-Consistency Improves Chain of Thought Reasoning in Language Models** (ICLR 2023). Sample multiple answers and take a majority vote. [Paper](https://research.google/pubs/self-consistency-improves-chain-of-thought-reasoning-in-language-models/)
- Huang et al. **Large Language Models Can Self-Improve** (EMNLP 2023). Use answers selected by self-consistency as pseudo-labels for fine-tuning. [Paper](https://aclanthology.org/2023.emnlp-main.67/)
- Rafailov et al. **Direct Preference Optimization: Your Language Model is Secretly a Reward Model** (NeurIPS 2023). Train from chosen and rejected candidates. [Paper](https://proceedings.neurips.cc/paper_files/paper/2023/hash/a85b405ed65c6477a4fe8302b5e06ce7-Abstract-Conference.html)
- Brown et al. **Language Models are Few-Shot Learners** (NeurIPS 2020). Background for experiments with in-context examples. [Paper](https://arxiv.org/abs/2005.14165)
- Zelikman et al. **STaR: Self-Taught Reasoner Bootstrapping Reasoning With Reasoning** (NeurIPS 2022). Fine-tune on generated rationales that lead to correct answers. [Paper](https://proceedings.nips.cc/paper_files/paper/2022/file/639a9a172c044fbb64175b5fad42e9a5-Paper-Conference.pdf)
- Yuan et al. **Self-Rewarding Language Models** (ICML 2024). Use model-generated judgments to construct preference data for DPO. [Paper](https://proceedings.mlr.press/v235/yuan24d)
- Shenfeld et al. **Self-Distillation Enables Continual Learning** (ICML 2026). Use the same model conditioned on demonstrations as a teacher. [Paper](https://proceedings.mlr.press/v306/shenfeld26a.html)


### Baseline benchmarks and evaluation

- Ma et al. **MMAR: A Challenging Benchmark for Deep Reasoning in Speech, Audio, Music, and Their Mix** (NeurIPS 2025). [Paper](https://proceedings.neurips.cc/paper_files/paper/2025/file/610a7d6507d55be70c6d13d0b663227d-Paper-Datasets_and_Benchmarks_Track.pdf) · [Dataset](https://huggingface.co/datasets/BoJack/MMAR)
- Bhattacharya et al. **Benchmarking and Confidence Evaluation of LALMs For Temporal Reasoning** (Interspeech 2025). Introduces TREA. [Paper](https://www.isca-archive.org/interspeech_2025/bhattacharya25b_interspeech.html) · [Dataset and evaluation code](https://github.com/iiscleap/Audio-LLM-benchmarking-uncertainty)
- Sakshi et al. **MMAU: A Massive Multi-Task Audio Understanding and Reasoning Benchmark** (ICLR 2025). The baseline uses the labeled test-mini split. [Paper](https://arxiv.org/abs/2410.19168) · [Dataset split](https://huggingface.co/datasets/gamma-lab-umd/MMAU-test-mini/tree/ccd9696c0111ea7060827598f310558df0b71b0a)
- Zen et al. **LibriTTS: A Corpus Derived from LibriSpeech for Text-to-Speech** (Interspeech 2019). The baseline uses `test-clean`. [Paper](https://doi.org/10.21437/Interspeech.2019-2441) · [OpenSLR dataset](https://www.openslr.org/60/)
- Du et al. **CosyVoice 3: Towards In-the-wild Speech Generation via Scaling-up and Post-training** (arXiv 2025). The baseline uses CV3-Hard `hard_en`. [Paper](https://arxiv.org/abs/2505.17589) · [CV3-Eval dataset and toolkit](https://github.com/FunAudioLLM/CV3-Eval)

### Optional experiments

- Cooper and Yamagishi. **How do Voices from Past Speech Synthesis Challenges Compare Today?** (SSW 2021). BVCC supplies human naturalness ratings for evaluating speech judges. [Paper](https://www.isca-archive.org/ssw_2021/cooper21_ssw.html) · [VoiceMOS 2022 Main Track data](https://zenodo.org/records/10691660)
- Kuan et al. **AQAScore: Evaluating Semantic Alignment in Text-to-Audio Generation via Audio Question Answering** (arXiv 2026). Uses the relative probability of yes and no answers to score audio. [Paper](https://arxiv.org/abs/2601.14728)
- Liu et al. **G-Eval: NLG Evaluation using GPT-4 with Better Human Alignment** (EMNLP 2023). Uses a probability-weighted average of rating values. [Paper](https://aclanthology.org/2023.emnlp-main.153/)
- Lin et al. **Hearing the Order: Investigating Position Bias in Large Audio-Language Models** (Interspeech 2026). The slide's figure compares the effect of answer positions on MMAR, MMAU, and MMLU. [Paper](https://arxiv.org/abs/2510.00628)
- Kim et al. **AudioCaps: Generating Captions for Audios in The Wild** (NAACL 2019). The test captions supply prompts for evaluating TTA. [Paper](https://aclanthology.org/N19-1011/) 
- Liu et al. **AudioLDM: Text-to-Audio Generation with Latent Diffusion Models** (ICML 2023). The codebase uses the AudioLDM evaluation toolkit to compute Fréchet Audio Distance (FAD) for TTA. [AudioLDM paper](https://arxiv.org/abs/2301.12503) · [AudioLDM evaluation toolkit](https://github.com/haoheliu/audioldm_eval) · [Original FAD paper](https://arxiv.org/abs/1812.08466)
- Wu et al. **Large-Scale Contrastive Language-Audio Pretraining with Feature Fusion and Keyword-to-Caption Augmentation** (ICASSP 2023). The codebase uses LAION-CLAP to score how well generated audio matches its prompt. [Paper](https://arxiv.org/abs/2211.06687) · [LAION-CLAP toolkit](https://github.com/LAION-AI/CLAP)


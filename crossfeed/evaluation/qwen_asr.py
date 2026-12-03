import os
from pathlib import Path

from crossfeed.evaluation.run_config import checkpoint
from crossfeed.utils import read_json


MODEL_ID = 'Qwen/Qwen3-ASR-1.7B'
REVISION = '7278e1e70fe206f11671096ffdd38061171dd6e5'
DEFAULT_BATCH_SIZE = 64
SAMPLE_RATE = 16000
MAX_CLIP_SECONDS = 30
MAX_NEW_TOKENS = 512
PROMPT = ('<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n'
          '<|im_start|>assistant\n')


def model_path():
    return Path(os.environ.get('QWEN_ASR_MODEL_PATH', 'checkpoints/Qwen3-ASR-1.7B'))


def model_metadata(batch_size):
    return dict(model=MODEL_ID, revision=REVISION, temperature=0.0, language='English',
                batch_size=batch_size, max_new_tokens=MAX_NEW_TOKENS)


def model_checkpoint(path=None):
    path = Path(path) if path is not None else model_path()
    index = path / 'model.safetensors.index.json'
    shards = set(read_json(index)['weight_map'].values()) if index.is_file() else set()
    if not shards or any(not (path / name).is_file() or (path / name).stat().st_size == 0 for name in shards):
        raise ValueError('Qwen3-ASR weights are missing. Run bash scripts/download_models.sh assignment.')
    return checkpoint(path, local=True)


def load_audio(path):
    import librosa

    wave, _ = librosa.load(str(path), sr=SAMPLE_RATE, mono=True)
    return wave


class QwenASR:
    def __init__(self, batch_size=DEFAULT_BATCH_SIZE, seed=531, gpu_memory_utilization=0.8):
        from vllm import LLM, SamplingParams

        path, _ = model_checkpoint()
        self.batch_size = batch_size
        self.llm = LLM(model=path, dtype='bfloat16', max_model_len=4096, max_num_seqs=batch_size,
                       max_num_batched_tokens=max(8192, batch_size * 512),
                       limit_mm_per_prompt={'audio': 1}, gpu_memory_utilization=gpu_memory_utilization,
                       generation_config='vllm', seed=seed)
        self.params = SamplingParams(temperature=0.0, max_tokens=MAX_NEW_TOKENS, skip_special_tokens=False)

    def transcribe(self, waves, *, language='English'):
        from vllm.multimodal.audio import split_audio

        prompt = PROMPT + (f'language {language}<asr_text>' if language else '')
        requests, positions = [], []
        transcripts = [[] for _ in waves]
        for index, wave in enumerate(waves):
            if len(wave) > MAX_CLIP_SECONDS * SAMPLE_RATE:
                chunks = split_audio(wave, SAMPLE_RATE, MAX_CLIP_SECONDS, 1.0, 1600)
            else:
                chunks = [wave] if len(wave) else []
            for chunk in chunks:
                requests.append(dict(prompt=prompt, multi_modal_data={'audio': (chunk, SAMPLE_RATE)}))
                positions.append(index)

        for start in range(0, len(requests), self.batch_size):
            end = start + self.batch_size
            outputs = self.llm.generate(requests[start:end], self.params, use_tqdm=False)
            for index, output in zip(positions[start:end], outputs, strict=True):
                completion = output.outputs[0]
                if completion.finish_reason == 'length':
                    raise RuntimeError('Qwen3-ASR reached its transcription token limit.')
                text = completion.text.rsplit('<asr_text>', 1)[-1].strip()
                transcripts[index].append(text.removesuffix('<|im_end|>').strip())
        return [' '.join(parts).strip() for parts in transcripts]

    def close(self):
        llm, self.llm = self.llm, None
        if llm is not None:
            llm.llm_engine.engine_core.shutdown()


def download():
    os.environ.setdefault('HF_HUB_DISABLE_XET', '1')
    from huggingface_hub import snapshot_download

    snapshot_download(repo_id=MODEL_ID, revision=REVISION, local_dir=model_path(),
                      allow_patterns=['*.json', '*.txt', '*.safetensors'])
    model_checkpoint()


if __name__ == '__main__':
    download()

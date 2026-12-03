import gc
import re
from contextlib import closing
from pathlib import Path

import numpy as np

from crossfeed.asr import edit_distance
from crossfeed.evaluation.qwen_asr import MODEL_ID, REVISION, SAMPLE_RATE, QwenASR
from crossfeed.evaluation.run_config import file_identity, output_lock, samples_identity
from crossfeed.normalizer import EnglishTextNormalizer
from crossfeed.utils import nonempty_file, read_json, write_json

REFERENCE_BATCH_SIZE = 32
normalize = EnglishTextNormalizer({})


def cache_key(source, transcript):
    return samples_identity([file_identity(source), transcript, MODEL_ID, REVISION])['sha256'][:24]


def words(text):
    return normalize(text).split()


def audit(text, truth, seconds):
    hypothesis, reference = words(text), words(truth)
    mismatch, prefix = min((edit_distance(reference[:n], hypothesis) / max(n, len(hypothesis), 1), n)
                           for n in range(1, len(reference) + 1))
    flags = []
    if not hypothesis:
        flags.append('empty')
    if mismatch > .5:
        flags.append('reference_prefix_mismatch')
    if len(hypothesis) > 6 * seconds + 5:
        flags.append('implausible_transcript_length')
    if any('؀' <= c <= 'ۿ' or '一' <= c <= '鿿' for c in text):
        flags.append('unexpected_script')
    if len(hypothesis) > len(reference) + 3:
        flags.append('longer_than_full_reference')
    return dict(prefix_normalized_edit_rate=mismatch, best_prefix_words=prefix, flags=flags)


def ctc_align(log_probs, labels, blank):
    labels = np.asarray(labels, dtype=np.int64)
    states = np.full(2 * len(labels) + 1, blank, dtype=np.int64)
    states[1::2] = labels
    frames, size = len(log_probs), len(states)
    dp = np.full(size, -np.inf)
    dp[0], dp[1] = log_probs[0, blank], log_probs[0, states[1]]
    back = np.zeros((frames, size), dtype=np.uint8)
    skip = np.zeros(size, dtype=bool)
    skip[2:] = (states[2:] != blank) & (states[2:] != states[:-2])
    for t in range(1, frames):
        previous = np.concatenate(([-np.inf], dp[:-1]))
        previous2 = np.concatenate(([-np.inf, -np.inf], dp[:-2]))
        previous2[~skip] = -np.inf
        choices = np.stack([dp, previous, previous2])
        which = choices.argmax(0)
        back[t] = which
        dp = choices[which, np.arange(size)] + log_probs[t, states]
    s = size - 1 if dp[-1] > dp[-2] else size - 2
    if not np.isfinite(dp[s]):
        raise ValueError('no valid alignment')
    path = np.zeros(frames, dtype=np.int64)
    path[-1] = s
    for t in range(frames - 1, 0, -1):
        s -= int(back[t, s])
        path[t - 1] = s
    spans = []
    for i, label in enumerate(labels):
        hit = np.flatnonzero(path == 2 * i + 1)
        if not len(hit):
            raise ValueError('missing aligned token')
        spans.append((int(hit[0]), int(hit[-1] + 1)))
    return spans


def recover(item, asr, ctc, processor):
    import soundfile as sf
    import torch
    from unison.pipelines.infer import _rms_normalize
    wave, sr = sf.read(item['source'], dtype='float32')
    if wave.ndim > 1:
        wave = wave.mean(axis=1)
    if sr != SAMPLE_RATE:
        from torchaudio.functional import resample
        wave = resample(torch.from_numpy(wave), sr, SAMPLE_RATE).numpy()
    full = asr.transcribe([wave])[0]
    truth, hypothesis = words(item['transcript']), words(full)
    if not hypothesis or edit_distance(truth, hypothesis) / max(len(truth), len(hypothesis), 1) > .35:
        raise ValueError(f'unresolved reference: {item["source"]}')
    labels = processor.tokenizer(re.sub("[^A-Z' ]", '', ' '.join(truth).upper()), add_special_tokens=False).input_ids
    inputs = processor(wave, sampling_rate=16000, return_tensors='pt')
    with torch.inference_mode():
        log_probs = ctc(**{k: v.to('cuda') for k, v in inputs.items()}).logits[0].log_softmax(-1).cpu().numpy()
    spans = ctc_align(log_probs, labels, ctc.config.pad_token_id)
    scale = len(wave) / 16000 / len(log_probs)
    aligned, begin = [], 0
    for i in range(len(labels) + 1):
        if i == len(labels) or labels[i] == processor.tokenizer.word_delimiter_token_id:
            if i > begin:
                aligned.append(dict(text=processor.tokenizer.decode(labels[begin:i], group_tokens=False),
                                    start=spans[begin][0] * scale, end=spans[i - 1][1] * scale))
            begin = i + 1
    start = max(0, aligned[0]['start'] - .10)
    eligible = [w for w in aligned if w['end'] + .08 - start <= 3.0]
    if not eligible:
        raise ValueError(f'no complete reference word: {item["source"]}')
    end = min(len(wave) / 16000, eligible[-1]['end'] + .08)
    speech = _rms_normalize(torch.from_numpy(wave[round(start * 16000):round(end * 16000)]).reshape(1, -1))
    speech = speech.reshape(-1).numpy()
    expected = ' '.join(w['text'] for w in eligible)
    cropped = asr.transcribe([speech])[0]
    a, b = words(expected), words(cropped)
    check = audit(cropped, item['transcript'], len(speech) / 16000)
    if check['flags'] or edit_distance(a, b) / max(len(a), len(b), 1) > .35:
        raise ValueError(f'unresolved CTC crop: {item["source"]}')
    return np.pad(speech, (0, 1600)), expected


def prepare_references(parents, cache):
    cache = Path(cache).resolve()
    with output_lock(cache, '.references.lock'):
        return prepare_cached_references(parents, cache)


def prepare_cached_references(parents, cache):
    import soundfile as sf
    import torch
    from transformers import AutoModelForCTC, AutoProcessor
    from unison.pipelines.infer import load_ref_audio
    requested = {r['ref_audio']: r['ref_text'] for r in parents}
    receipts, pending = {}, []
    for source, transcript in sorted(requested.items()):
        key = cache_key(source, transcript)
        wav = cache / f'{key}.wav'
        receipt = wav.with_suffix('.json')
        if receipt.is_file() and nonempty_file(wav):
            receipts[source] = read_json(receipt)
            continue
        wave = load_ref_audio(source, target_sr=16000, max_ref_duration=3, device='cpu', silence_search_s=.5,
                              silence_threshold_db=-40, tail_pad_s=.1)
        pending.append(dict(source=source, transcript=transcript, wave=wave.reshape(-1).numpy(), wav=wav))
    if not pending:
        return receipts
    ctc = processor = None
    with closing(QwenASR(batch_size=REFERENCE_BATCH_SIZE, gpu_memory_utilization=0.5)) as asr:
        for start in range(0, len(pending), REFERENCE_BATCH_SIZE):
            batch = pending[start:start + REFERENCE_BATCH_SIZE]
            texts = asr.transcribe([r['wave'][:-1600] for r in batch])
            for item, text in zip(batch, texts, strict=True):
                wave = item['wave']
                check = audit(text, item['transcript'], len(wave[:-1600]) / SAMPLE_RATE)
                if check['flags']:
                    if ctc is None:
                        name = 'facebook/wav2vec2-large-960h-lv60-self'
                        processor = AutoProcessor.from_pretrained(name)
                        ctc = AutoModelForCTC.from_pretrained(name).to('cuda').eval()
                    wave, text = recover(item, asr, ctc, processor)
                wav = item['wav']
                tmp = wav.with_suffix('.tmp.wav')
                sf.write(tmp, wave, SAMPLE_RATE, subtype='FLOAT', format='WAV')
                tmp.replace(wav)
                receipts[item['source']] = dict(source=item['source'], wav=str(wav), text=text,
                                                recovered=bool(check['flags']))
                write_json(wav.with_suffix('.json'), receipts[item['source']])
    del ctc
    gc.collect()
    torch.cuda.empty_cache()
    return receipts

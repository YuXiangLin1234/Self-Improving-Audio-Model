import math
import os
import string
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import numpy as np

from crossfeed.evaluation.qwen_asr import DEFAULT_BATCH_SIZE, SAMPLE_RATE, QwenASR, load_audio, model_metadata
from crossfeed.utils import write_json, write_jsonl


def normalize(text):
    from zhon.hanzi import punctuation
    for mark in punctuation + string.punctuation:
        if mark != "'":
            text = text.replace(mark, '')
    return text.replace('  ', ' ').lower()


def score_text(reference, hypothesis):
    import jiwer
    truth, hypo = normalize(reference), normalize(hypothesis)
    measures = jiwer.process_words(truth, hypo)
    n = measures.hits + measures.substitutions + measures.deletions
    errors = measures.substitutions + measures.deletions + measures.insertions
    return dict(errors=errors, n_reference=n, wer=errors / n, normalized_ref=truth, normalized_hyp=hypo)


def trim_for_asr(source, target):
    import librosa
    import soundfile as sf
    wav = load_audio(source)
    start, end = 0, len(wav)
    if float(np.max(np.abs(wav))) > 1e-8:
        _, (a, b) = librosa.effects.trim(wav, top_db=40)
        start, end = max(0, int(a) - 4000), min(len(wav), int(b) + 4000)
    Path(target).parent.mkdir(parents=True, exist_ok=True)
    sf.write(target, wav[start:end], SAMPLE_RATE, subtype='FLOAT', format='WAV')
    return str(target)


def corpus_wer(items, out_dir, dataset, trim, seed=531, *, asr_batch_size=DEFAULT_BATCH_SIZE):
    out_dir = Path(out_dir)
    scored = [trim_for_asr(item['wav'], out_dir / 'trimmed' / Path(item['wav']).name) if trim else str(item['wav'])
              for item in items]
    hypotheses = []
    with closing(QwenASR(batch_size=asr_batch_size, seed=seed)) as asr:
        for start in range(0, len(scored), asr_batch_size):
            batch = scored[start:start + asr_batch_size]
            hypotheses.extend(asr.transcribe([load_audio(path) for path in batch]))
            if start % (16 * asr_batch_size) == 0 or len(hypotheses) == len(scored):
                print(f'[wer] {dataset}: transcribed {len(hypotheses)}/{len(scored)}', flush=True)
    rows = [dict(id=item['id'], ref=item['text'], hyp=hyp, wav=path, **score_text(item['text'], hyp))
            for item, hyp, path in zip(items, hypotheses, scored, strict=True)]
    errors, total = sum(r['errors'] for r in rows), sum(r['n_reference'] for r in rows)
    summary = dict(n=len(rows), corpus_wer=100 * errors / total, total_errors=errors, total_reference_words=total,
                   asr=model_metadata(asr_batch_size))
    write_jsonl(out_dir / 'wer.jsonl', rows)
    write_json(out_dir / 'wer_summary.json', summary)
    return summary, {r['id']: r['wav'] for r in rows}


def resample_prompt(path, out_dir):
    import soundfile as sf
    if sf.info(str(path)).samplerate == 16000:
        return str(path)
    target = Path(out_dir) / 'prompts_16k' / Path(path).name
    if not target.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(['sox', '-D', str(path), '-e', 'floating-point', '-b', '32', str(target), 'rate', '16000'],
                       check=True)
    return str(target)


def similarity(targets, prompts, out_dir, cv3_root):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prompts = {uid: resample_prompt(prompts[uid], out_dir) for uid in targets}
    (out_dir / 'hyp_wavs.scp').write_text(''.join(f'{uid} {targets[uid]}\n' for uid in sorted(targets)))
    (out_dir / 'prompt_wavs.scp').write_text(''.join(f'{uid} {prompts[uid]}\n' for uid in sorted(targets)))
    speaker = Path(cv3_root) / 'utils' / '3D-Speaker'
    log = out_dir / 'spk_simi_scores.txt'
    subprocess.run([sys.executable, str(Path(cv3_root) / 'scripts' / 'eval_speaker_similarity.py'),
                    '--model_id', 'damo/speech_eres2net_sv_en_voxceleb_16k',
                    '--local_model_dir', str(speaker / 'pretrained'), '--prompt_wavs', str(out_dir / 'prompt_wavs.scp'),
                    '--hyp_wavs', str(out_dir / 'hyp_wavs.scp'), '--log_file', str(log), '--devices', '0'],
                   check=True, env={**os.environ, 'PYTHONPATH': os.pathsep.join([str(speaker),
                                                                                os.environ.get('PYTHONPATH', '')])})
    scores, average = {}, None
    for line in log.read_text().splitlines():
        uid, _, value = line.split()
        if uid == 'avg':
            average = float(value)
        else:
            scores[uid] = float(value)
    if set(scores) != set(targets) or average is None or not all(map(math.isfinite, scores.values())):
        raise RuntimeError(f'incomplete speaker similarity scores in {log}')
    summary = dict(n=len(scores), sim=average / 100)
    write_json(out_dir / 'sim_summary.json', summary)
    return summary

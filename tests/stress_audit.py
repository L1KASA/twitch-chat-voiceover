# -*- coding: utf-8 -*-
import argparse
import csv
import json
import os
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault('HF_HOME', str(ROOT / 'cache' / 'huggingface'))
os.environ.setdefault('TORCH_HOME', str(ROOT / 'cache' / 'torch'))

from stress import load_accentizer, parse_stress_index, phonemize_text, synthesize_chunks
from textproc import sanitize_text

REDUCED_VOWELS = {'ʌ', 'ə', 'ɐ'}


class EspeakVoice:
    def __init__(self):
        from piper.phonemize_espeak import EspeakPhonemizer
        self._phonemizer = EspeakPhonemizer()

    def phonemize(self, text):
        return self._phonemizer.phonemize('ru', text)


class IdentityAccentizer:
    def process_all(self, text):
        return text


def norm(text):
    return text.lower().replace('ё', 'е')


def primary_stresses(phonemes):
    result = []
    vowel_index = 0
    pending = False
    vowels = set('aɑɐʌəeɛiɪoɵuʊyɨʉæœø')
    for phoneme in phonemes:
        if phoneme == 'ˈ':
            pending = True
        elif phoneme in vowels:
            if pending:
                result.append(vowel_index)
                pending = False
            vowel_index += 1
    return result


def has_reduced_stress(groups):
    for group in groups:
        for i, phoneme in enumerate(group[:-1]):
            if phoneme == 'ˈ' and group[i + 1] in REDUCED_VOWELS:
                return True
    return False


def load_cases(path):
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    return [
        {'id': i + 1, 'category': row[0], 'text': row[1], 'target': row[2], 'expected': row[3]}
        for i, row in enumerate(data['cases'])
    ]


def audit_accents(cases, accentizer):
    for case in cases:
        try:
            records = accentizer.analyze(case['text'])
            record = next((r for r in records if norm(r['word']) == norm(case['target'])), None)
            if record is None:
                case.update(actual='', stress_ok=False, source='missing', probability=None)
            else:
                case.update(
                    actual=record['out'],
                    stress_ok=norm(record['out']) == norm(case['expected']),
                    source=record.get('source', ''),
                    probability=record.get('prob'),
                )
        except Exception as exc:
            case.update(actual='', stress_ok=False, source='error', probability=None, error=repr(exc))
    return cases


def audit_phonemes(cases, voice, accentizer):
    identity = IdentityAccentizer()
    for case in cases:
        try:
            groups = phonemize_text(voice, case['expected'], identity)
            stresses = primary_stresses([p for group in groups for p in group])
            expected_index = parse_stress_index(case['expected'])
            case['manual_phoneme_ok'] = expected_index is None or expected_index in stresses
            case['manual_reduced_stress'] = has_reduced_stress(groups)
            if not case['manual_phoneme_ok'] or case['manual_reduced_stress']:
                case['manual_phonemes'] = groups
        except Exception as exc:
            case['manual_phoneme_ok'] = False
            case['manual_reduced_stress'] = True
            case['manual_error'] = repr(exc)
        try:
            groups = phonemize_text(voice, case['text'], accentizer)
            case['auto_reduced_stress'] = has_reduced_stress(groups)
            if case['auto_reduced_stress']:
                case['auto_phonemes'] = groups
        except Exception as exc:
            case['auto_reduced_stress'] = True
            case['auto_error'] = repr(exc)
    return cases


def audit_edges(voice, accentizer):
    checks = []

    def add(name, passed, actual, expected):
        checks.append({'name': name, 'passed': bool(passed), 'actual': actual, 'expected': expected})

    groups = phonemize_text(voice, 'з+амок', None)
    stresses = primary_stresses([p for group in groups for p in group])
    add('manual_stress_without_ruaccent', 0 in stresses, groups, 'primary stress on vowel 0')

    clean = sanitize_text('т+ы')
    add('short_manual_stress_sanitizer', clean == 'т+ы', clean, 'т+ы')

    for text in ('не за что', 'в 121 доме'):
        adjusted = phonemize_text(voice, text, accentizer)
        raw = list(voice.phonemize(text))
        add('phrasal_pronunciation:' + text, adjusted == raw, adjusted, raw)

    text = 'ёлка-невеличка'
    adjusted = phonemize_text(voice, text, accentizer)
    raw = list(voice.phonemize(text))
    adjusted_count = len(primary_stresses([p for group in adjusted for p in group]))
    raw_count = len(primary_stresses([p for group in raw for p in group]))
    add('compound_stresses_preserved', adjusted_count == raw_count, adjusted_count, raw_count)
    return checks


def audio_metrics(audio, sample_rate, elapsed):
    import numpy as np
    audio = np.asarray(audio)
    duration = len(audio) / sample_rate if sample_rate else 0.0
    absolute = np.abs(audio) if audio.size else np.zeros(1)
    return {
        'duration': duration,
        'elapsed': elapsed,
        'rtf': elapsed / duration if duration > 0 else None,
        'peak': float(np.max(absolute)) if audio.size else 0.0,
        'rms': float(np.sqrt(np.mean(np.square(audio, dtype=np.float64)))) if audio.size else 0.0,
        'clipped_fraction': float(np.mean(absolute >= 0.999)) if audio.size else 1.0,
        'silence_fraction': float(np.mean(absolute < 0.0001)) if audio.size else 1.0,
        'finite': bool(np.all(np.isfinite(audio))),
    }


def select_stratified(cases, limit):
    if limit <= 0:
        return []
    pools = defaultdict(list)
    for case in cases:
        pools[case['category']].append(case['id'])
    order = ['dota', 'homograph', 'common', 'chat']
    selected = []
    while len(selected) < min(limit, len(cases)) and any(pools.values()):
        for category in order:
            pool = pools[category]
            if pool and len(selected) < limit:
                selected.append(pool.pop(len(pool) // 2))
    return selected


def summarize_audio(records):
    ok = [r for r in records if r.get('ok')]
    if not ok:
        return {'total': len(records), 'ok': 0, 'failures': len(records)}
    return {
        'total': len(records),
        'ok': len(ok),
        'failures': len(records) - len(ok),
        'nonfinite': sum(not r['finite'] for r in ok),
        'duration_total': sum(r['duration'] for r in ok),
        'duration_median': statistics.median(r['duration'] for r in ok),
        'rtf_median': statistics.median(r['rtf'] for r in ok if r['rtf'] is not None),
        'rtf_mean': statistics.mean(r['rtf'] for r in ok if r['rtf'] is not None),
        'clipped_cases': sum(r['clipped_fraction'] > 0 for r in ok),
        'max_clipped_fraction': max(r['clipped_fraction'] for r in ok),
        'silent_cases': sum(r['rms'] < 0.001 for r in ok),
        'rms_median': statistics.median(r['rms'] for r in ok),
    }


def audit_audio(cases, output_dir, svc_limit, model, use_dictionary, overrides_path):
    import librosa
    import numpy as np
    import soundfile as sf
    from piper import PiperVoice

    output_dir.mkdir(parents=True, exist_ok=True)
    audio_dir = output_dir / 'audio'
    audio_dir.mkdir(exist_ok=True)
    voice = PiperVoice.load(ROOT / 'models' / 'ru_RU-irina-medium.onnx', use_cuda=False)
    accentizer = load_accentizer(
        model=model, threads=2, use_dictionary=use_dictionary, overrides_path=overrides_path,
    )
    selected = set(select_stratified(cases, svc_limit))
    cache = {}
    piper_records = []
    for number, case in enumerate(cases, 1):
        started = time.perf_counter()
        try:
            chunks = list(synthesize_chunks(voice, case['text'], accentizer, max_seconds=20.0))
            sample_rate = chunks[0][0]
            audio = np.concatenate([chunk for _, chunk in chunks]).astype(np.float32)
            elapsed = time.perf_counter() - started
            metrics = audio_metrics(audio, sample_rate, elapsed)
            metrics.update(id=case['id'], ok=bool(audio.size) and metrics['finite'])
            if case['id'] in selected:
                cache[case['id']] = (sample_rate, audio)
                sf.write(audio_dir / f"{case['id']:03d}_piper.wav", audio, sample_rate)
        except Exception as exc:
            metrics = {'id': case['id'], 'ok': False, 'error': repr(exc)}
        piper_records.append(metrics)
        case['piper'] = metrics
        if number % 20 == 0 or number == len(cases):
            print(f'Piper: {number}/{len(cases)}', flush=True)

    svc_records = []
    if selected:
        import torch
        from so_vits_svc_fork.inference.core import Svc

        config_path = ROOT / 'models' / 'yennefer' / 'TW3_F_Yennefer_Rus (config).json'
        model_path = ROOT / 'models' / 'yennefer' / 'TW3_F_Yennefer_Rus (G_500).pth'
        speaker = next(iter(json.loads(config_path.read_text(encoding='utf-8-sig'))['spk']))
        svc = Svc(net_g_path=model_path.as_posix(), config_path=config_path.as_posix(), device='cuda:0')
        for number, case_id in enumerate(sorted(selected), 1):
            case = cases[case_id - 1]
            started = time.perf_counter()
            try:
                sample_rate, audio = cache[case_id]
                audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=svc.target_sample)
                with torch.no_grad():
                    result = svc.infer_silence(
                        audio.astype(np.float32), speaker=speaker, auto_predict_f0=True,
                        f0_method='dio', db_thresh=-20, max_chunk_seconds=20.0,
                    )
                torch.cuda.synchronize()
                result = np.clip(np.nan_to_num(result), -1, 1).astype(np.float32)
                elapsed = time.perf_counter() - started
                metrics = audio_metrics(result, svc.target_sample, elapsed)
                metrics.update(id=case_id, ok=bool(result.size) and metrics['finite'])
                sf.write(audio_dir / f'{case_id:03d}_yennefer.wav', result, svc.target_sample)
            except Exception as exc:
                metrics = {'id': case_id, 'ok': False, 'error': repr(exc)}
            svc_records.append(metrics)
            case['svc'] = metrics
            print(f"SVC: {number}/{len(selected)}", flush=True)
        del svc
        torch.cuda.empty_cache()
    return piper_records, svc_records


def write_results(cases, edge_checks, piper_records, svc_records, output_dir, model):
    output_dir.mkdir(parents=True, exist_ok=True)
    categories = {}
    for category in sorted({case['category'] for case in cases}):
        subset = [case for case in cases if case['category'] == category]
        correct = sum(case['stress_ok'] for case in subset)
        categories[category] = {
            'total': len(subset), 'correct': correct, 'accuracy': correct / len(subset),
        }
    correct = sum(case['stress_ok'] for case in cases)
    manual_failures = [case['id'] for case in cases if not case['manual_phoneme_ok']]
    reduced = [case['id'] for case in cases if case['auto_reduced_stress']]
    summary = {
        'model': model,
        'cases': len(cases),
        'stress': {
            'correct': correct, 'total': len(cases), 'accuracy': correct / len(cases),
            'by_category': categories,
            'failures': [
                {key: case.get(key) for key in ('id', 'category', 'text', 'target', 'expected', 'actual', 'source', 'probability')}
                for case in cases if not case['stress_ok']
            ],
        },
        'phonemes': {
            'manual_failures': manual_failures,
            'manual_reduced_stress': [case['id'] for case in cases if case['manual_reduced_stress']],
            'auto_reduced_stress': reduced,
        },
        'edge_checks': edge_checks,
        'piper': summarize_audio(piper_records),
        'svc': summarize_audio(svc_records),
    }
    (output_dir / 'results.json').write_text(
        json.dumps({'summary': summary, 'cases': cases}, ensure_ascii=False, indent=2), encoding='utf-8',
    )
    columns = [
        'id', 'category', 'text', 'target', 'expected', 'actual', 'stress_ok', 'source', 'probability',
        'manual_phoneme_ok', 'manual_reduced_stress', 'auto_reduced_stress',
    ]
    with (output_dir / 'cases.csv').open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(cases)
    return summary


def main():
    parser = argparse.ArgumentParser(description='Mass audit of Russian stress, phonemes and TTS audio.')
    parser.add_argument('--corpus', type=Path, default=ROOT / 'tests' / 'stress_corpus.json')
    parser.add_argument('--output', type=Path, default=ROOT / 'output' / 'stress_audit')
    parser.add_argument('--audio', action='store_true', help='synthesize every case with Piper')
    parser.add_argument('--model', choices=('small', 'medium', 'large', 'cascade'), default='small')
    parser.add_argument('--dictionary', action='store_true', help='enable the full RUAccent dictionary')
    parser.add_argument('--no-overrides', action='store_true', help='disable stress_overrides.json')
    parser.add_argument('--svc-limit', type=int, default=0, help='also convert a stratified subset through SVC')
    args = parser.parse_args()

    cases = load_cases(args.corpus)
    overrides_path = None if args.no_overrides else ROOT / 'stress_overrides.json'
    accentizer = load_accentizer(
        model=args.model, threads=2, use_dictionary=args.dictionary, overrides_path=overrides_path,
    )
    if accentizer is None:
        raise RuntimeError('ruaccent is required for the audit')
    audit_accents(cases, accentizer)
    if args.audio or args.svc_limit:
        from piper import PiperVoice
        voice = PiperVoice.load(ROOT / 'models' / 'ru_RU-irina-medium.onnx', use_cuda=False)
    else:
        voice = EspeakVoice()
    audit_phonemes(cases, voice, accentizer)
    edge_checks = audit_edges(voice, accentizer)
    piper_records, svc_records = [], []
    if args.audio or args.svc_limit:
        piper_records, svc_records = audit_audio(
            cases, args.output, args.svc_limit, args.model, args.dictionary, overrides_path,
        )
    model_name = args.model + ('+dictionary' if args.dictionary else '') + ('+no_overrides' if args.no_overrides else '')
    summary = write_results(cases, edge_checks, piper_records, svc_records, args.output, model_name)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print('Results:', args.output)


if __name__ == '__main__':
    main()

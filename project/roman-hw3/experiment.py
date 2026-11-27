"""HW3 FAR-Trans temporal Encoder experiment and matched age ablation."""
import argparse
from collections import Counter
from datetime import date
from importlib.metadata import version
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

import starter

MODEL = 'mlx-community/Qwen2.5-0.5B-Instruct-4bit'
HALF_LIVES = (7, 30, 90, 365)
LETTERS = 'ABCD'
PROMPT = (
    'Choose a half-life for weighting this investor purchase history to predict '
    'purchases in the next 30 days. Each row [asset alias, days ago] is one past '
    'buy. A null age means the exact age is withheld. Closely spaced recent bursts favor short memory. Repeated purchases '
    'across long periods favor longer memory. Only use these events. '
    'A = 7 days, B = 30 days, C = 90 days, D = 365 days. Answer with one letter.\n'
    'Events (oldest first): '
)


def histories(data, protocol):
    cutoff = date.fromisoformat(protocol['cutoff'])
    eligible = set(protocol['eligible_assets'])
    events = starter.scan_recent_events(data, protocol['cutoff'], eligible)
    return {
        uid: [(isin, (cutoff - date.fromisoformat(ts)).days)
              for ts, isin, kind in sorted(events.get(uid, [])) if kind == 'Buy'][-60:]
        for uid in protocol['users']
    }


def weights(events, half_life):
    result = Counter()
    for asset, age in events:
        if age <= 0:
            raise ValueError('Nonhistorical event')
        result[asset] += 2 ** (-age / half_life)
    return dict(result)


def starter_run(data, out, cutoff, responses=None):
    command = [sys.executable, str(Path(starter.__file__)), 'run', '--data-dir', str(data),
               '--output-dir', str(out), '--cutoff', cutoff]
    if responses:
        command += ['--stage', 'encoder', '--responses', str(responses), '--on-invalid', 'fallback']
    started = perf_counter()
    subprocess.run(command, check=True)
    return json.loads((out / 'protocol.json').read_text()), perf_counter() - started


def write_responses(path, protocol, histories, choices):
    with path.open('w') as stream:
        for uid, half_life in choices.items():
            response = dict(user_id=uid, stage='encoder', protocol_hash=protocol['protocol_hash'],
                            history_weights=weights(histories[uid], half_life))
            stream.write(json.dumps(response) + '\n')


def build_prompt(events, include_age):
    aliases = {asset: f'i{i}' for i, asset in enumerate(sorted({a for a, _ in events}))}
    return PROMPT + json.dumps([(aliases[asset], age if include_age else None)
                                for asset, age in events])


def infer(model, tokenizer, test, include_age, log):
    import mlx.core as mx

    choices = {}
    failures = []
    choice_tokens = [tokenizer.encode(letter, add_special_tokens=False) for letter in LETTERS]
    if any(len(tokens) != 1 for tokens in choice_tokens):
        raise ValueError('Each choice must be one token')
    token_ids = mx.array([tokens[0] for tokens in choice_tokens])
    started = perf_counter()
    with log.open('w') as stream:
        for uid, events in test.items():
            prompt = build_prompt(events, include_age)
            entry = dict(user_id=uid, prompt=prompt)
            try:
                tokens = tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}],
                                                        add_generation_prompt=True, tokenize=True)
                logits = model(mx.array([tokens]))[0, -1, token_ids].astype(mx.float32).tolist()
                if not all(math.isfinite(x) for x in logits):
                    raise ValueError('Nonfinite choice logits')
                winner = max(range(len(LETTERS)), key=logits.__getitem__)
                choices[uid] = HALF_LIVES[winner]
                entry.update(choice=LETTERS[winner], half_life=choices[uid], logits=logits)
            except (RuntimeError, ValueError) as error:
                entry['error'] = str(error)
                failures.append(uid)
            stream.write(json.dumps(entry) + '\n')
            stream.flush()
    return choices, len(failures), perf_counter() - started


def compare(data, out, protocol, events, method, choice):
    path = out / f'{method}_responses.jsonl'
    write_responses(path, protocol, events, choice)
    actual, seconds = starter_run(data, out / method, protocol['cutoff'], path)
    if actual != protocol:
        raise ValueError(f'{method}: evaluation protocol mismatch')
    metrics = json.loads((out / method / 'metrics.json').read_text())
    return metrics['methods']['custom'], seconds, len(metrics['custom_failures'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    out, data = args.out, args.data
    out.mkdir(parents=True, exist_ok=False)

    started = perf_counter()
    validation, _ = starter_run(data, out / 'validation_baselines', '2021-05-02')
    val_events = histories(data, validation)
    validation_scores = {}
    for h in HALF_LIVES:
        row, _, fails = compare(data, out, validation, val_events, f'validation_{h}',
                                dict.fromkeys(val_events, h))
        assert fails == 0
        validation_scores[h] = row['ndcg_at_10']
    fixed = max(HALF_LIVES, key=lambda h: (validation_scores[h], -h))
    validation_seconds = perf_counter() - started
    protocol, baseline_seconds = starter_run(data, out / 'baseline', '2021-06-01')

    started = perf_counter()
    test = histories(data, protocol)
    history_seconds = perf_counter() - started
    results = {'baseline': {'scoring_seconds': baseline_seconds}}
    for method, h in [('fixed_validation', fixed), ('fixed_7', 7)]:
        metrics, seconds, fails = compare(data, out, protocol, test, method, dict.fromkeys(test, h))
        results[method] = dict(metrics=metrics, scoring_seconds=seconds, fallback_users=fails)

    import mlx.core as mx
    from mlx_lm import load

    started = perf_counter()
    model, tokenizer = load(str(args.model.resolve()))
    model_load_seconds = perf_counter() - started
    for method, show_ages in [('llm_full', True), ('llm_masked', False)]:
        choices, inference_fails, inference_seconds = infer(
            model, tokenizer, test, show_ages, out / f'{method}_inference.jsonl')
        metrics, score_seconds, fallback = compare(data, out, protocol, test, method, choices)
        assert inference_fails == fallback
        results[method] = dict(metrics=metrics, scoring_seconds=score_seconds, fallback_users=fallback,
                               choices=dict(Counter(choices.values())), inference_seconds=inference_seconds)

    pilot = dict(model=MODEL, revision=Path(__file__).with_name('model_revision.txt').read_text().strip(),
                 hardware=subprocess.check_output(['sysctl','-n','machdep.cpu.brand_string'], text=True).strip(),
                 device=str(mx.default_device()), os=platform.platform(), python=platform.python_version(),
                 packages={name: version(name) for name in ('mlx','mlx-lm','transformers')},
                 decoding='Greedy constrained single next-token choice over A/B/C/D; no sampling or retries.',
                 protocol_hash=protocol['protocol_hash'], users=len(test), eligible=len(protocol['eligible_assets']),
                 validation_scores=validation_scores, selected_half_life=fixed, validation_seconds=validation_seconds,
                 history_seconds=history_seconds, model_load_seconds=model_load_seconds, runs=results)
    starter.json_file(out / 'run.json', pilot)
    print(json.dumps(pilot, indent=2))


if __name__ == '__main__':
    main()

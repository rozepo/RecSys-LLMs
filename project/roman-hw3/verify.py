"""Independently reconstruct test labels and verify the saved rankings."""
import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=Path('results'))
    args = parser.parse_args()
    protocol = json.loads((args.out / 'baseline/protocol.json').read_text())
    users, eligible = set(protocol['users']), set(protocol['eligible_assets'])
    actual = defaultdict(set)
    with (args.data / 'transactions.csv').open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            uid, isin, ts = row['customerID'], row['ISIN'], row['timestamp'][:10]
            if (uid in users and isin in eligible and row['transactionType'] == 'Buy'
                    and int(row['transactionID']) >= 0
                    and protocol['cutoff'] <= ts < protocol['end_exclusive']):
                actual[uid].add(isin)
    methods = ('baseline', 'fixed_validation', 'fixed_7', 'llm_full', 'llm_masked')
    all_runs, all_lists = {}, {}
    total = 0
    for run in methods:
        folder = args.out / run
        assert json.loads((folder / 'protocol.json').read_text()) == protocol
        rankings = defaultdict(dict)
        with (folder / 'predictions.csv').open(newline='') as stream:
            for row in csv.DictReader(stream):
                ranking = rankings[row['method'], row['user_id']]
                rank = int(row['rank'])
                assert rank not in ranking
                ranking[rank] = row['ISIN']
        metrics = json.loads((folder / 'metrics.json').read_text())
        recorded = {}
        with (folder / 'per_user.csv').open(newline='') as stream:
            for row in csv.DictReader(stream):
                key = row['method'], row['user_id']
                assert key not in recorded
                recorded[key] = row
        assert set(recorded) == set(rankings) == {(m, u) for m in metrics['methods'] for u in users}
        scores = defaultdict(dict)
        for (method, uid), ranking in rankings.items():
            assert set(ranking) == set(range(1, 11))
            assert len(set(ranking.values())) == 10 and set(ranking.values()) <= eligible
            hits = [r for r in sorted(ranking) if ranking[r] in actual[uid]]
            ideal = math.fsum(1 / math.log2(r + 1) for r in range(1, min(10, len(actual[uid])) + 1))
            gain = math.fsum(1 / math.log2(r + 1) for r in hits)
            ndcg = gain / ideal if ideal else 0
            row = recorded[method, uid]
            assert int(row['relevant_count']) == len(actual[uid])
            assert math.isclose(ndcg, float(row['ndcg_at_10']), abs_tol=1e-12)
            scores[method][uid] = ndcg
        for method, by_user in scores.items():
            block = metrics['methods'][method]
            assert block['users'] == len(users)
            active = [score for uid, score in by_user.items() if actual[uid]]
            assert block['nonempty_truth_users'] == len(active)
            assert math.isclose(math.fsum(by_user.values()) / len(users), block['ndcg_at_10'], abs_tol=1e-12)
            assert math.isclose(math.fsum(active) / len(active), block['ndcg_at_10_nonempty'], abs_tol=1e-12)
        all_runs[run] = scores
        all_lists[run] = rankings
        total += len(recorded)
    for run in methods[1:]:
        assert all(all_runs[run][m] == s for m, s in all_runs['baseline'].items())

    tested = ('llm_full', 'llm_masked')
    inference = {}
    for run in tested:
        records = [json.loads(line) for line in (args.out / f'{run}_inference.jsonl').read_text().splitlines()]
        assert [r['user_id'] for r in records] == protocol['users']
        inference[run] = {r['user_id']: r for r in records}
        for record in records:
            if 'choice' in record:
                winner = max(range(4), key=record['logits'].__getitem__)
                assert record['choice'] == 'ABCD'[winner]
                assert record['half_life'] == (7,30,90,365)[winner]
    prefix = 'Events (oldest first): '
    for uid in protocol['users']:
        full = inference['llm_full'][uid]['prompt']
        masked = inference['llm_masked'][uid]['prompt']
        assert full.split(prefix)[0] == masked.split(prefix)[0]
        inputs = json.loads(full.split(prefix)[1])
        assert len(inputs) <= 60 and all(isinstance(age,int) and age > 0 for _,age in inputs)
        assert [[alias,None] for alias,_ in inputs] == json.loads(masked.split(prefix)[1])

    def compare_to(reference):
        deltas = Counter()
        ranks_changed = 0
        by_active = Counter()
        for uid in protocol['users']:
            delta = all_runs['llm_full']['custom'][uid] - all_runs[reference]['custom'][uid]
            status = 'same' if abs(delta) < 1e-12 else 'better' if delta > 0 else 'worse'
            deltas[status] += 1
            if actual[uid]:
                by_active[status] += 1
            ranks_changed += all_lists['llm_full']['custom',uid] != all_lists[reference]['custom',uid]
        return dict(scores=dict(deltas), scores_on_active=dict(by_active), ranks_changed=ranks_changed)

    def example(uid):
        truth = sorted(actual[uid])
        rows = {}
        for run in methods[1:]:
            ranking = all_lists[run]['custom',uid]
            rows[run] = dict(hits=[rank for rank in sorted(ranking) if ranking[rank] in truth],
                             ranklist=[ranking[r] for r in sorted(ranking)],
                             ndcg=all_runs[run]['custom'][uid])
            if run in tested:
                rows[run]['half_life'] = inference[run][uid].get('half_life')
        return dict(relevant_assets=truth, methods=rows,
                    history_events=len(json.loads(inference['llm_full'][uid]['prompt'].split(prefix)[1])))

    scores = all_runs['llm_full']['custom']
    active = [uid for uid in protocol['users'] if actual[uid]]
    failure = next((uid for uid in active if scores[uid] < all_runs['fixed_validation']['custom'][uid]), None)
    unchanged = next((uid for uid in active if all_lists['llm_full']['custom',uid] ==
                      all_lists['fixed_validation']['custom',uid]), None)
    worked = next((uid for uid in active if 0 < scores[uid] < 1), None)
    coverage = {}
    for run in methods:
        for method in all_runs[run]:
            if run != 'baseline' and method != 'custom':
                continue
            count = sum(len(set(all_lists[run][method,uid].values()) & actual[uid]) for uid in active)
            coverage[method if run == 'baseline' else run] = dict(
                truth_hits=count, truth_total=sum(len(actual[uid]) for uid in active),
                users_with_hits=sum(all_runs[run][method][uid] > 0 for uid in active))
    evidence = dict(verified_rows=total, nonempty=len(active),
                    paired={run:compare_to(run) for run in ('fixed_validation','fixed_7','llm_masked')},
                    choices_changed=sum(inference['llm_full'][uid].get('choice') !=
                                        inference['llm_masked'][uid].get('choice') for uid in users),
                    coverage=coverage, failure=example(failure) if failure else None,
                    unchanged=example(unchanged) if unchanged else None,
                    worked_example=example(worked) if worked else None)
    (args.out / 'verification.json').write_text(json.dumps(evidence, indent=2) + '\n')
    print(json.dumps(evidence, indent=2))


if __name__ == '__main__':
    main()

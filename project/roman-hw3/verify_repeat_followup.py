"""Check baselines and quantify paired change on the held-out window."""
from collections import Counter
import argparse
import math
from pathlib import Path
import json
import random

import repeat_followup as followup
from experiment import build_prompt, weights
import starter

def binary_ndcg(ranking, relevant):
    if not relevant:
        return 0.
    gains = [1/math.log2(i+1) for i in range(1,11)]
    return math.fsum(gain for asset,gain in zip(ranking,gains) if asset in relevant)/math.fsum(
        gains[:min(len(relevant),10)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--starter-out', type=Path, required=True)
    args = parser.parse_args()
    out, data = args.out, args.data
    output=json.loads((out/'summary.json').read_text())
    config=json.loads((out/'frozen_config.json').read_text())
    assert output['config']==config
    held=followup.cohort(data,config['test_cutoff'],config['users'])
    users=held['users']
    starter_run=args.starter_out
    direct=json.loads((starter_run/'protocol.json').read_text())
    assert users==direct['users'] and sorted(held['eligible'])==direct['eligible_assets']
    assert held['end']==direct['end_exclusive'] and not direct['exclude_seen']
    baseline=json.loads((starter_run/'metrics.json').read_text())
    for method,result in baseline['methods'].items():
        replay=output['baseline'][method]
        for key, value in result.items():
            if key.startswith('ndcg_'):
                assert math.isclose(value,replay[key],rel_tol=0,abs_tol=1e-12)
            else:
                assert value==replay[key]
    predictions=[json.loads(line) for line in (out/'inference.jsonl').read_text().splitlines()]
    assert [row['user_id'] for row in predictions]==users
    choices={r['user_id']:r['half_life'] for r in predictions if 'half_life' in r}
    assert len(users)-len(choices)==output['qwen_fallbacks']
    assert dict(Counter(str(v) for v in choices.values())) == {k:v for k,v in output['qwen_choices'].items() if v}
    for r in predictions:
        uid=r['user_id']
        assert r['prompt']==build_prompt(held['prompts'][uid],True)
        if 'half_life' in r:
            logit=r['logits']
            assert all(math.isfinite(v) for v in logit)
            assert (7,30,90,365)[max(range(4),key=logit.__getitem__)]==r['half_life']
    scores={}
    variants={'fixed_repeat_fusion':{},'qwen_repeat_fusion':choices}
    h,s,m,c=config['selected']
    for name, model_choices in variants.items():
        by_user=[]
        for uid in users:
            source=held['lists'][uid]
            lists=[held['repeats'][uid][model_choices.get(uid,h)],source['latest_buy_or_sell'],
                   source['recent_market'],source['cbf'],source['popularity']]
            combined=Counter()
            for rs,w in zip(lists,[1,s,m,c,.15]):
                for index,asset in enumerate(rs[:50],11):
                    combined[asset]+=w/index
            ranking=[asset for asset,score in sorted(combined.items(),key=lambda pair:(-pair[1],pair[0]))][:10]
            assert len(set(ranking))==10 and set(ranking)<=held['eligible']
            by_user.append(binary_ndcg(ranking,held['truth'].get(uid,set())))
        assert math.isclose(math.fsum(by_user)/len(users),output[name]['ndcg_at_10'],abs_tol=1e-12)
        scores[name]=by_user
    conventional=('popularity','cbf','latest_buy','latest_buy_or_sell')
    for name in conventional:
        by_user=[binary_ndcg(held['lists'][u][name][:10],held['truth'].get(u,set())) for u in users]
        assert math.isclose(math.fsum(by_user)/len(users),output['baseline'][name]['ndcg_at_10'],abs_tol=1e-12)
        scores[name]=by_user
    assets, _, _, _, _, _=starter.load_data(data,config['test_cutoff'],30)
    features={asset:starter.tokens(row) for asset,row in assets.items()}
    temporal_cbf=[]
    for uid in users:
        if uid in choices:
            content=starter.content_scores(weights(held['prompts'][uid],choices[uid]),features)
            ranking=starter.order(content)[:10] if any(content.values()) else held['lists'][uid]['popularity'][:10]
        else:
            ranking=held['lists'][uid]['cbf'][:10]
        starter.validate_ranking(ranking,held['eligible'])
        temporal_cbf.append(binary_ndcg(ranking,held['truth'].get(uid,set())))
    scores['hw3_qwen_temporal_cbf']=temporal_cbf
    active=[x for x,u in zip(temporal_cbf,users) if held['truth'].get(u)]
    old_qwen=dict(ndcg_at_10=math.fsum(temporal_cbf)/len(users),
                  ndcg_at_10_nonempty=math.fsum(active)/len(active))
    best=max(conventional,key=lambda method:output['baseline'][method]['ndcg_at_10'])
    comparisons={}
    for a,b in [('fixed_repeat_fusion',best),('qwen_repeat_fusion','fixed_repeat_fusion')]:
        gaps=[x-y for x,y in zip(scores[a],scores[b])]
        rng=random.Random(42)
        samples=sorted(math.fsum(rng.choices(gaps,k=len(users)))/len(users) for _ in range(3000))
        comparisons[f'{a} vs {b}']=dict(
            delta=math.fsum(gaps)/len(users),
            better=sum(g>1e-12 for g in gaps),worse=sum(g<-1e-12 for g in gaps),
            descriptive_paired_bootstrap_95=[samples[75],samples[2924]])
    info=dict(users=len(users),verified_user_method_rows=len(users)*len(scores),
              baseline_with_best_observed_holdout_score=best,
              hw3_qwen_temporal_cbf=old_qwen,comparisons=comparisons)
    (out/'check.json').write_text(json.dumps(info,indent=2)+'\n')
    print(json.dumps(info,indent=2))

if __name__=='__main__':
    main()

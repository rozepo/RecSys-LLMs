"""Study repeat-aware ranking on separate FAR-Trans development windows."""
import argparse
from collections import defaultdict
from datetime import date
from itertools import product
import json
import math
from pathlib import Path
from time import perf_counter

import starter
from experiment import infer

VALIDATION = ('2021-05-02', '2021-06-01')
TEST = '2021-07-01'
GRID = list(product((7,30,90), (0.,.5,1.), (0.,.5), (0.,.5)))


def order(scores):
    return sorted(scores,key=lambda k:(-scores[k],k))


def rrf(ranks, weights):
    combined = defaultdict(float)
    for ranking, weight in zip(ranks, weights):
        if weight:
            for i,asset in enumerate(ranking,1):
                combined[asset] += weight / (10+i)
    return order(combined)[:10]


def evaluate(predictions, truth, users, eligible):
    points = []
    for uid,prediction in zip(users,predictions):
        starter.validate_ranking(prediction, eligible)
        points.append({'relevant_count':len(truth.get(uid, set())),
                       'ndcg_at_10':starter.ndcg10(prediction,truth.get(uid,set()))})
    return starter.aggregate(points)


def cohort(data, cutoff, limit):
    assets, profiles, history, truth, end, excluded = starter.load_data(data,cutoff,30)
    users = starter.select_users(profiles,history,'warm',limit,None)
    if len(users) != limit:
        raise ValueError('Insufficient warm users')
    eligible = set(assets)
    features = {asset:starter.tokens(row) for asset,row in assets.items()}
    pop = starter.popularity_scores(history,assets)
    events = starter.scan_recent_events(data,cutoff,assets)
    current = date.fromisoformat(cutoff)
    recent_market = dict.fromkeys(assets,0.)
    lists, prompts, repeats = {}, {}, {}
    for rows in events.values():
        last = {}
        for ts, asset, kind in rows:
            if kind == 'Buy' and (asset not in last or ts > last[asset]):
                last[asset] = ts
        for asset,ts in last.items():
            recent_market[asset] += 2 ** (-(current-date.fromisoformat(ts)).days/30)
    pop_rank = order(pop)
    market_rank = order(recent_market)
    mini = {uid:{'eligible_asset_ids':eligible} for uid in users}
    recent = starter.recency_rankings(mini,pop,events,k=50)
    for uid in users:
        buys = [(asset,(current-date.fromisoformat(ts)).days)
                for ts,asset,kind in sorted(events[uid]) if kind=='Buy'][-60:]
        assert buys and all(age>0 for _,age in buys)
        prompts[uid] = buys
        rep = {}
        for h in (7,30,90,365):
            score = defaultdict(float)
            for asset,age in buys:
                score[asset] += 2 ** (-age/h)
            rep[h] = order(score)
        repeats[uid] = rep
        cbf = starter.content_scores(history[uid],features)
        lists[uid] = dict(popularity=pop_rank, recent_market=market_rank,
                          cbf=order(cbf if any(cbf.values()) else pop),
                          **recent[uid])
    repeat_truth = sum(len(set(history[u]) & truth.get(u,set())) for u in users)
    truth_total = sum(len(truth.get(u,set())) for u in users)
    return dict(cutoff=cutoff,end=end,users=users,eligible=eligible,truth=truth,
                lists=lists,repeats=repeats,prompts=prompts,repeat_truth=repeat_truth,
                truth_total=truth_total,excluded=excluded)


def base_scores(c):
    names = ('popularity','cbf','latest_buy','latest_buy_or_sell','recent_market')
    return {key:evaluate([c['lists'][uid][key][:10] for uid in c['users']],
                         c['truth'],c['users'],c['eligible']) for key in names}


def model_score(c, params, choices=None):
    h, recent_weight, market_weight, similarity_weight = params
    ranks = []
    for uid in c['users']:
        src = c['lists'][uid]
        user_h = choices.get(uid,h) if choices is not None else h
        # A small popularity term guarantees an eligible fill for short histories.
        ranks.append(rrf([c['repeats'][uid][user_h][:50],src['latest_buy_or_sell'][:50],
                          src['recent_market'][:50],src['cbf'][:50],src['popularity'][:50]],
                         [1.,recent_weight,market_weight,similarity_weight,.15]))
    return evaluate(ranks,c['truth'],c['users'],c['eligible'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--model',required=True,type=Path)
    parser.add_argument('--users',default=500,type=int)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    started=perf_counter()
    folds=[cohort(args.data,cutoff,args.users) for cutoff in VALIDATION]
    validation=[(p,[model_score(c,p)['ndcg_at_10'] for c in folds]) for p in GRID]
    picked,vals=max(validation,key=lambda x: (sum(x[1]),tuple(-v for v in x[0])))
    config=dict(validation_cutoffs=VALIDATION,test_cutoff=TEST,users=args.users,
                rule='starter deterministic warm SHA ordering; same users and universe within each window',
                selected=picked,validation_scores=vals,grid=validation)
    starter.json_file(args.out/'frozen_config.json',config)
    print('Frozen selection',picked,'validation',vals,flush=True)
    held=cohort(args.data,TEST,args.users)
    baselines=base_scores(held)
    fixed=model_score(held,picked)
    print('Held-out fixed result',fixed,flush=True)
    print('Held-out baselines',json.dumps(baselines),flush=True)
    classical_seconds=perf_counter()-started
    from mlx_lm import load
    model,tokenizer=load(str(args.model.resolve()))
    choices, failures, seconds = infer(model, tokenizer, held['prompts'],True,args.out/'inference.jsonl')
    qwen=model_score(held,picked,choices)
    result=dict(config=config,baseline=baselines,fixed_repeat_fusion=fixed,qwen_repeat_fusion=qwen,
                qwen_choices={str(h):list(choices.values()).count(h) for h in (7,30,90,365)},
                qwen_fallbacks=failures,qwen_inference_seconds=seconds,classical_seconds=classical_seconds,
                held_out=dict(cutoff=held['cutoff'],end=held['end'],eligible=len(held['eligible']),
                              truth_total=held['truth_total'],repeat_truth=held['repeat_truth']))
    starter.json_file(args.out/'summary.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='config'},indent=2))

if __name__=='__main__':
    main()

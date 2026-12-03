"""Reproduce the final report's main tables from saved ranks and pooled ratings."""
import json
from pathlib import Path
from statistics import mean
from report_experiment import STRATEGIES, METRICS, ci, kappa, score

root = Path(__file__).resolve().parents[1]
p = root / 'results'
sample = json.loads((p/'dev10_sample.json').read_text())
run = p/'dev10_run'
manifest = json.loads((run/'manifest.json').read_text())
config = manifest['identity']['config']
n_boot, seed = config['bootstrap_samples'], config['seed']
saved = json.loads((p/'pooled_report_ratings.json').read_text())
rating = {qid: saved['by_question'][qid] for qid in saved['bootstrap_question_order']}
rankings = {}
for q in sample['questions']:
    qid = q['question_id']
    row = json.loads((run/(qid+'.json')).read_text())
    per_strategy = {s: score(row['retrieval'][s], q['evaluation']['gold_sections']) for s in STRATEGIES}
    assert per_strategy == row['metrics'], qid
    rankings[qid] = per_strategy

table1 = {s: {m: mean(r[s][m] for r in rankings.values()) for m in METRICS} for s in STRATEGIES}
table2 = {c: {'correctness_mean': mean(r[c][0] for r in rating.values()),
              'faithfulness_rate': mean(r[c][1] for r in rating.values())}
          for c in sorted(next(iter(rating.values())))}
gains = {h: [r['rewrite_'+h][0]-r['latest_'+h][0] for r in rating.values()]
         for h in ('without_history','with_history')}
table3 = {'rewrite_minus_latest_'+h: ci(g,n_boot,seed) for h,g in gains.items()}
table3['gain_without_minus_gain_with'] = ci([a-b for a,b in zip(*gains.values())],n_boot,seed)

def agreement(which):
    pairs = [(i,j) for i,row in enumerate(saved['agreement_counts'][which])
             for j,count in enumerate(row) for _ in range(count)]
    return kappa(*zip(*pairs), ordinal=(which=='correctness'))

faithfulness = {s: {str(hit): mean(r[s+'_with_history'][1]-r[s+'_without_history'][1]
                                  for qid,r in rating.items() if rankings[qid][s]['hit5']==hit)
                    for hit in (0,1)} for s in STRATEGIES}
retrieval_contrasts = {
    'rewrite_minus_'+s: {m: ci([r['rewrite'][m]-r[s][m] for r in rankings.values()],n_boot,seed)
                        for m in METRICS}
    for s in ('latest','history')
}
print(json.dumps({'table_1':table1, 'retrieval_contrasts':retrieval_contrasts,
                  'table_2':table2, 'table_3':table3,
                  'correctness_weighted_kappa':agreement('correctness'),
                  'faithfulness_kappa':agreement('faithfulness'),
                  'faithfulness_change_by_hit5':faithfulness},indent=2))

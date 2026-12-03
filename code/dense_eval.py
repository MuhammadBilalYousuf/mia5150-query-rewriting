"""Dense-retrieval extension: same index, same queries, same metrics as the BM25 study.

What it measures (for every query strategy, on dev and/or held-out):
  Recall@5, Hit@5, MRR@10, nDCG@5   (section level, the team's experiment.score)
  Doc Hit@5                          (any section of a gold document in the top 5)
  Stale@5                            (a non-gold section that grounded an earlier agent turn is in the top 5)
and paired differences dense - BM25 with 95% bootstrap CIs (10,000 resamples, seed 5150).

Put this file next to the team's experiment.py and data/multidoc2dial.zip.

Colab (GPU optional; ~13k sections embed in ~1-3 min on a T4, ~10 min on CPU):
  pip install -q sentence-transformers
  # dev: reuses the latest/history/rewrite queries saved in your GPU run
  python dense_eval.py --dev-sample results/dev10_sample.json --dev-run results/dev10_run
  # held-out: latest + history only (no rewrites exist for validation yet)
  python dense_eval.py --heldout 300
  # both at once, other model
  python dense_eval.py --dev-sample ... --dev-run ... --heldout 300 --model intfloat/e5-small-v2

Plumbing test without downloading a model:  --mock  (TF-IDF vectors; NOT a dense result)
"""
import argparse, json, random, statistics as st, sys, time
from pathlib import Path
import numpy as np
import report_experiment as E

# Instruction prefixes the model cards ask for (wrong/missing prefixes measurably hurt these models).
PREFIX = {
    'BAAI/bge-small-en-v1.5': ('Represent this sentence for searching relevant passages: ', ''),
    'BAAI/bge-base-en-v1.5': ('Represent this sentence for searching relevant passages: ', ''),
    'intfloat/e5-small-v2': ('query: ', 'passage: '),
    'intfloat/e5-base-v2': ('query: ', 'passage: '),
    'sentence-transformers/all-MiniLM-L6-v2': ('', ''),
}


class Encoder:
    def __init__(self, model, mock=False, max_len=512):
        self.mock, self.name = mock, ('MOCK-TFIDF' if mock else model)
        self.qp, self.pp = PREFIX.get(model, ('', ''))
        if mock:
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.vec = TfidfVectorizer(token_pattern=r'[a-z0-9]+', lowercase=True)
        else:
            from sentence_transformers import SentenceTransformer
            self.m = SentenceTransformer(model)
            self.m.max_seq_length = max_len
            self.tok = self.m.tokenizer
        self.max_len = max_len
        self.n_truncated = 0

    def fit_passages(self, texts, cache=None):
        if self.mock:
            X = self.vec.fit_transform(texts)
            return X
        if cache and Path(cache).exists():
            return np.load(cache)
        X = self.m.encode([self.pp + t for t in texts], batch_size=64, normalize_embeddings=True,
                          show_progress_bar=True, convert_to_numpy=True)
        if cache:
            np.save(cache, X)
        return X

    def keep_end(self, text):
        """Encoders truncate from the END, which would cut off the current question
        in a long history query. Keep the LAST tokens instead (drop oldest turns)."""
        if self.mock:
            return text
        budget = self.max_len - len(self.tok(self.qp, add_special_tokens=False)['input_ids']) - 2
        ids = self.tok(text, add_special_tokens=False)['input_ids']
        if len(ids) <= budget:
            return text
        self.n_truncated += 1
        return self.tok.decode(ids[-budget:])

    def queries(self, texts):
        texts = [self.keep_end(t) for t in texts]
        if self.mock:
            return self.vec.transform(texts)
        return self.m.encode([self.qp + t for t in texts], batch_size=32, normalize_embeddings=True,
                             convert_to_numpy=True)


def topk(Q, P, k=10):
    S = Q @ P.T
    S = S.toarray() if hasattr(S, 'toarray') else S
    idx = np.argsort(-S, axis=1, kind='stable')[:, :k]
    return idx


def prev_secs(docs, turns, ti, dom):
    s = set()
    for t in turns[:ti]:
        if t['role'] == 'agent':
            for r in t.get('references', []):
                sp = docs[dom][r['doc_id']]['spans'].get(str(r['id_sp']))
                if sp:
                    s.add((dom, r['doc_id'], str(sp['id_sec'])))
    return s


def metrics(ranked_keys, gold, prev):
    sc = E.score([{'key': list(k)} for k in ranked_keys], [list(g) for g in gold])
    gd = {g[1] for g in gold}
    sc['dochit5'] = float(any(k[1] in gd for k in ranked_keys[:5]))
    sc['stale5'] = float(bool(set(ranked_keys[:5]) & (prev - set(gold))))
    return sc


def ci(v, n=10000):
    r = random.Random(5150)
    e = sorted(st.mean(r.choices(v, k=len(v))) for _ in range(n))
    return [round(st.mean(v), 3), [round(e[int(.025 * n)], 3), round(e[int(.975 * n) - 1], 3)]]


M = ('recall5', 'hit5', 'mrr10', 'ndcg5', 'dochit5', 'stale5')


def evaluate(label, items, strategies, enc, P, keys, bm25, docs, dial):
    """items: list of (question_dict, {strategy: query_text})."""
    res = {'n': len(items), 'dense': {}, 'bm25': {}, 'dense_minus_bm25': {}}
    for s in strategies:
        qtexts = [qq[s] for _, qq in items]
        idx = topk(enc.queries(qtexts), P, 10)
        d_rows, b_rows = [], []
        for (q, qq), row in zip(items, idx):
            dom, turns = dial[q['dialogue_id']]
            ti = next(i for i, t in enumerate(turns) if t['turn_id'] == q['turn_id'])
            prev = prev_secs(docs, turns, ti, dom)
            gold = [tuple(g) for g in q['evaluation']['gold_sections']]
            d_rows.append(metrics([keys[i] for i in row], gold, prev))
            b_rows.append(metrics([tuple(x['key']) for x in bm25.search(qq[s])], gold, prev))
        res['dense'][s] = {m: round(st.mean(r[m] for r in d_rows), 3) for m in M}
        res['bm25'][s] = {m: round(st.mean(r[m] for r in b_rows), 3) for m in M}
        res['dense_minus_bm25'][s] = {m: ci([a[m] - b[m] for a, b in zip(d_rows, b_rows)])
                                      for m in ('recall5', 'mrr10', 'dochit5', 'stale5')}
        res.setdefault('_per_item', {})[s] = d_rows
    # strategy comparisons within dense
    pi = res.pop('_per_item')
    for a, b in (('rewrite', 'latest'), ('history', 'latest'), ('rewrite', 'history')):
        if a in pi and b in pi:
            res[f'dense_{a}_minus_{b}'] = {m: ci([x[m] - y[m] for x, y in zip(pi[a], pi[b])])
                                           for m in ('recall5', 'mrr10', 'dochit5')}
    print(f'\n== {label} (n={len(items)}) | encoder {enc.name} | history queries truncated: {enc.n_truncated}')
    print(f"{'strategy':9s} {'retriever':9s} " + ' '.join(f'{m:>8s}' for m in M))
    for s in strategies:
        for r in ('bm25', 'dense'):
            print(f'{s:9s} {r:9s} ' + ' '.join(f'{res[r][s][m]:8.3f}' for m in M))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='BAAI/bge-small-en-v1.5')
    ap.add_argument('--dev-sample'); ap.add_argument('--dev-run')
    ap.add_argument('--heldout', type=int, default=0, help='number of validation dialogues (0 = skip)')
    ap.add_argument('--mock', action='store_true')
    ap.add_argument('--out', default='results/dense_eval.json')
    a = ap.parse_args()

    enc = Encoder(a.model, a.mock)
    out = {'encoder': enc.name, 'prefixes': [enc.qp, enc.pp], 'seed': 5150}
    t0 = time.time()

    def setup(split):
        docs, ds, sections, _ = E.load_data(split)
        keys = [tuple(s['key']) for s in sections]
        cache = None if a.mock else f"results/dense_{a.model.replace('/', '_')}_sections.npy"
        if cache: Path(cache).parent.mkdir(parents=True, exist_ok=True)
        P = enc.fit_passages([s['text'] for s in sections], cache)
        dial = {d['dial_id']: (dom, d['turns']) for dom, L in ds.items() for d in L}
        return docs, ds, sections, keys, P, E.BM25(sections, 1.5, .75), dial

    if a.dev_sample and a.dev_run:
        docs, ds, sections, keys, P, bm25, dial = setup('train')
        sample = E.read_json(a.dev_sample)['questions'] if hasattr(E, 'read_json') else json.load(open(a.dev_sample))['questions']
        items = []
        for q in sample:
            run = json.load(open(Path(a.dev_run) / f"{q['question_id']}.json"))
            items.append((q, run['queries']))           # exact queries used in the BM25 run
        out['dev'] = evaluate('DEV (training split)', items, ['latest', 'history', 'rewrite'],
                              enc, P, keys, bm25, docs, dial)
    if a.heldout:
        enc.n_truncated = 0
        docs, ds, sections, keys, P, bm25, dial = setup('validation')
        qs = E.sample_questions(E.candidates(docs, ds, True), a.heldout, 5150)
        items = []
        for q in qs:
            hist = '\n'.join(f"{x['role']}: {x['content']}" for x in q['history'])
            items.append((q, {'latest': q['question'], 'history': hist + '\nuser: ' + q['question']}))
        out['heldout'] = evaluate('HELD-OUT (validation split)', items, ['latest', 'history'],
                                  enc, P, keys, bm25, docs, dial)
    out['seconds'] = round(time.time() - t0, 1)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(a.out, 'w'), indent=1)
    print(f'\nwrote {a.out} ({out["seconds"]} s)')
    if a.mock:
        print('NOTE: --mock uses TF-IDF vectors to test the plumbing. These are NOT dense-retrieval results.')


if __name__ == '__main__':
    main()

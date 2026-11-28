"""MIA5150 controlled conversational retrieval experiment. Python 3.10+."""
from __future__ import annotations
import argparse
import collections
import csv
import hashlib
import importlib.metadata
import json
import math
import platform
import random
import re
import statistics
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_URL = 'https://doc2dial.github.io/multidoc2dial/file/multidoc2dial.zip'
STRATEGIES = ('latest', 'history', 'rewrite')
METRICS = ('recall5', 'hit5', 'mrr10', 'ndcg5')

def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')
    temp.replace(path)

def read(path):
    return json.loads(Path(path).read_text())

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

def tokenize(text):
    return re.findall(r'[a-z0-9]+', text.lower())

def download():
    target = ROOT / 'data/multidoc2dial.zip'
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        with urllib.request.urlopen(DATA_URL, timeout=90) as response:
            payload = response.read()
        # Validate the complete archive before writing; never extract untrusted paths.
        target.write_bytes(payload)
    with zipfile.ZipFile(target) as archive:
        if archive.testzip() is not None:
            raise ValueError('Corrupt archive; remove data/multidoc2dial.zip and download again.')
    return target

def load_data(split='train'):
    archive = download()
    with zipfile.ZipFile(archive) as z:
        doc_bytes = z.read('multidoc2dial/multidoc2dial_doc.json')
        dial_bytes = z.read(f'multidoc2dial/multidoc2dial_dial_{split}.json')
        documents = json.loads(doc_bytes)['doc_data']
        dialogues = json.loads(dial_bytes)['dial_data']
        train = json.loads(z.read('multidoc2dial/multidoc2dial_dial_train.json'))['dial_data']
    hashes = {'document_json_sha256': hashlib.sha256(doc_bytes).hexdigest(),
              'dialogue_json_sha256': hashlib.sha256(dial_bytes).hexdigest(),
              'archive_sha256': hashlib.sha256(archive.read_bytes()).hexdigest()}
    if split != 'train':
        train_ids = {d['dial_id'] for ds in train.values() for d in ds}
        overlap = train_ids & {d['dial_id'] for ds in dialogues.values() for d in ds}
        if overlap:
            raise ValueError(f'Train/{split} dialogue overlap: {len(overlap)}')
    sections = {}
    for domain, docs in documents.items():
        for doc_id, doc in docs.items():
            for span in doc['spans'].values():
                key = (domain, doc_id, str(span['id_sec']))
                text = doc['title'] + '\n' + span['text_sec']
                if key in sections and sections[key]['text'] != text:
                    raise ValueError('Inconsistent text for section ' + str(key))
                sections[key] = {'key': list(key), 'text': text}
    return documents, dialogues, list(sections.values()), hashes

def candidates(documents, dialogues, solution_only=False):
    result = []
    for domain, ds in dialogues.items():
        for dialogue in ds:
            turns = dialogue['turns']
            eligible = []
            for i, turn in enumerate(turns):
                if turn['role'] != 'user' or not turn.get('da', '').startswith('query'):
                    continue
                if not any(t['role'] == 'user' for t in turns[:i]):
                    continue
                agent = next((t for t in turns[i+1:] if t['role'] == 'agent'), None)
                if not agent or (solution_only and agent['da'] != 'respond_solution'):
                    continue
                refs = agent.get('references', [])
                gold = []
                valid = bool(refs)
                for ref in refs:
                    doc = documents.get(domain, {}).get(ref.get('doc_id'))
                    span = doc.get('spans', {}).get(str(ref.get('id_sp'))) if doc else None
                    if span is None:
                        valid = False
                        break
                    key = [domain, ref['doc_id'], str(span['id_sec'])]
                    if key not in gold:
                        gold.append(key)
                if not valid or not gold:
                    continue
                eligible.append({'dialogue_id': dialogue['dial_id'], 'turn_id': turn['turn_id'],
                    'question': turn['utterance'],
                    'history': [{'role': 'user' if t['role'] == 'user' else 'assistant',
                                 'content': t['utterance']} for t in turns[:i]],
                    'evaluation': {'gold_sections': gold, 'reference_answer': agent['utterance'],
                        'target_act': agent['da'], 'target_turn_id': agent['turn_id'],
                        'references': refs}})
            if eligible:
                result.append(eligible)
    return result

def sample_questions(groups, n, seed):
    if n > len(groups):
        raise ValueError(f'Requested {n} dialogues, only {len(groups)} eligible')
    rng = random.Random(seed)
    return [rng.choice(group) for group in rng.sample(groups, n)]

class BM25:
    def __init__(self, sections, k1=1.5, b=.75):
        self.sections, self.k1, self.b = sections, k1, b
        self.lengths = []
        self.postings = collections.defaultdict(list)
        for i, section in enumerate(sections):
            counts = collections.Counter(tokenize(section['text']))
            self.lengths.append(sum(counts.values()))
            for term, freq in counts.items():
                self.postings[term].append((i, freq))
        self.avgdl = statistics.mean(self.lengths) if self.lengths else 1

    def search(self, query, k=10):
        scores = collections.defaultdict(float)
        n = len(self.sections)
        for term in sorted(set(tokenize(query))):
            posting = self.postings.get(term, ())
            idf = math.log(1 + (n-len(posting)+.5)/(len(posting)+.5))
            for i, freq in posting:
                norm = freq + self.k1*(1-self.b+self.b*self.lengths[i]/self.avgdl)
                scores[i] += idf * freq*(self.k1+1)/norm
        ranked = sorted(scores, key=lambda i: (-scores[i], i))[:k]
        return [{'key': self.sections[i]['key'], 'score': scores[i],
                 'text': self.sections[i]['text']} for i in ranked]

def score(ranked, gold):
    relevant = {tuple(k) for k in gold}
    if not relevant:
        raise ValueError('Cannot score without gold sections')
    hits = [tuple(s['key']) in relevant for s in ranked[:10]]
    dcg = sum(1/math.log2(i+2) for i, hit in enumerate(hits[:5]) if hit)
    ideal = sum(1/math.log2(i+2) for i in range(min(5, len(relevant))))
    return {'recall5': sum(hits[:5])/len(relevant), 'hit5': float(any(hits[:5])),
            'mrr10': next((1/(i+1) for i,h in enumerate(hits) if h), 0.),
            'ndcg5': dcg/ideal}

def means(rows):
    return {metric: statistics.mean(r[metric] for r in rows) for metric in METRICS}

def prepare(args):
    docs, ds, sections, hashes = load_data(args.split)
    groups = candidates(docs, ds, args.solution_only)
    qs = sample_questions(groups, args.n, args.seed)
    solutions = [i for i,q in enumerate(qs) if q['evaluation']['target_act']=='respond_solution']
    answer_indices = random.Random(args.seed+1).sample(solutions, min(50, len(solutions)))
    human_indices = random.Random(args.seed+2).sample(answer_indices, min(15, len(answer_indices)))
    for i,q in enumerate(qs):
        q['question_id'] = f'q{i:04d}'
        q['answer_selected'] = i in answer_indices
        q['human_selected'] = i in human_indices
    obj = {'split':args.split, 'seed':args.seed, 'n':len(qs), 'eligible_dialogues':len(groups),
           'solution_only':args.solution_only, 'hashes':hashes,
           'sampling_protocol':'sample eligible dialogues in dataset order; choose one eligible query per dialogue',
           'answer_sampling_seed':args.seed+1, 'human_sampling_seed':args.seed+2,
           'questions':qs}
    if Path(args.out).exists():
        raise ValueError('Output exists. Choose a new sample filename to preserve earlier work.')
    dump(args.out, obj)
    print(json.dumps({k:v for k,v in obj.items() if k!='questions'}, indent=2))

def baseline(args):
    started = time.perf_counter()
    docs, ds, sections, hashes = load_data('train')
    qs = sample_questions(candidates(docs,ds),args.n,args.seed)
    index = BM25(sections)
    rows = []
    for q in qs:
        ranked = index.search(q['question'])
        rows.append({**q,'retrieved':ranked,'metrics':score(ranked,q['evaluation']['gold_sections'])})
    result = {'status':'fresh implementation; not established as an exact reproduction of the missing original script',
        'split':'train','seed':args.seed,'n':len(qs), 'documents':sum(len(x) for x in docs.values()),
        'sections':len(sections), 'hashes':hashes,'metrics':means([r['metrics'] for r in rows]),
        'hit_count':sum(r['metrics']['hit5'] for r in rows),
        'elapsed_seconds_including_data_read':time.perf_counter()-started,
        'gpu_hours':0,'paid_api_cost':0,'target_acts':dict(collections.Counter(q['evaluation']['target_act'] for q in qs)),
        'sampling_protocol':'sample eligible dialogues in dataset order; choose one eligible query per dialogue',
        'bm25':{'k1':1.5,'b':.75,'tokenization':'lowercase [a-z0-9]+; unique query terms; no stopwords/stemming',
                'tie_break':'section corpus insertion order', 'empty_query':'no retrieved sections'},
        'original_reported_metrics':{'recall5':.270,'hit5':.280,'mrr10':.154},
        'results':rows}
    if Path(args.out).exists():
        raise ValueError('Output exists; choose a new filename')
    dump(args.out,result)
    print(json.dumps({k:v for k,v in result.items() if k!='results'},indent=2))

def retain_history(history, tokenizer, budget):
    def render(items):
        return '\n'.join(f"{x['role']}: {x['content']}" for x in items)
    remaining=list(history)
    while remaining and len(tokenizer.encode(render(remaining),add_special_tokens=False))>budget:
        remaining.pop(0)
    return render(remaining), len(remaining)!=len(history)

def build_messages(instruction,question,history='',passages=None):
    # Deliberately never serialise the sample's evaluation/reference fields.
    payload={'original_question':question}
    if history:
        payload['preceding_conversation']=history
    if passages is not None:
        payload['retrieved_passages']=[{'number':i+1,'text':p} for i,p in enumerate(passages)]
    return [{'role':'system','content':instruction},
            {'role':'user','content':json.dumps(payload,ensure_ascii=False)}]

class Generator:
    def __init__(self,config):
        try:
            import torch
            from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, set_seed
            from huggingface_hub import model_info
        except ImportError as exc:
            raise RuntimeError('GPU dependencies missing. Install requirements-gpu.txt in a CUDA session.') from exc
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA GPU required for this planned 4-bit runner. Use the supplied Colab notebook.')
        self.torch=torch
        set_seed(config['seed'])
        # Resolve the mutable revision once, and use its exact commit for weights and tokenizer.
        self.revision=model_info(config['model_id'],revision=config['model_revision']).sha
        self.tokenizer=AutoTokenizer.from_pretrained(config['model_id'],revision=self.revision)
        quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',
                                bnb_4bit_compute_dtype=torch.float16,bnb_4bit_use_double_quant=True)
        torch.cuda.synchronize()
        start=time.perf_counter()
        self.model=AutoModelForCausalLM.from_pretrained(config['model_id'],revision=self.revision,
            quantization_config=quant,device_map={'':0},torch_dtype=torch.float16).eval()
        self.load_seconds=time.perf_counter()-start
        self.metadata={'model_id':config['model_id'],'resolved_revision':self.revision,
            'gpu':torch.cuda.get_device_name(0),'load_seconds':self.load_seconds,
            'versions':{p:importlib.metadata.version(p) for p in
                        ['torch','transformers','accelerate','bitsandbytes','huggingface-hub']},
            'python':platform.python_version(),'gpu_total_memory_gib':torch.cuda.get_device_properties(0).total_memory/2**30}

    def generate(self,messages,limit):
        t=self.torch
        inputs=self.tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,
                    return_tensors='pt',return_dict=True).to(self.model.device)
        n=inputs['input_ids'].shape[-1]
        if n+limit>int(self.model.config.max_position_embeddings):
            raise ValueError('Input exceeds context window; do not silently truncate the question/evidence.')
        t.cuda.reset_peak_memory_stats();t.cuda.synchronize();start=time.perf_counter()
        with t.inference_mode():
            result=self.model.generate(**inputs,do_sample=False,max_new_tokens=limit,
                pad_token_id=self.tokenizer.eos_token_id)
        t.cuda.synchronize();elapsed=time.perf_counter()-start
        return {'text':self.tokenizer.decode(result[0,n:],skip_special_tokens=True).strip(),
            'seconds':elapsed,'input_tokens':int(n),'output_tokens':int(result.shape[-1]-n),
            'peak_allocated_gib':t.cuda.max_memory_allocated()/2**30,
            'peak_reserved_gib':t.cuda.max_memory_reserved()/2**30,
            'messages':messages}

def run(args):
    sample=read(args.sample);config=read(args.config)
    if args.answers_only and args.retrieval_only:
        raise ValueError('Choose at most one of --answers-only or --retrieval-only')
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    runner=Generator(config)
    identity={'config':config,'sample_sha256':digest(sample),
              'resolved_revision':runner.revision,'implementation_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    manifest_path=out/'manifest.json'
    if manifest_path.exists():
        previous=read(manifest_path)
        if previous['identity']!=identity:
            raise ValueError('Resume refused: config, sample, code or model revision changed. Use a new run directory.')
    else:
        dump(manifest_path,{'identity':identity,'runtime':runner.metadata,'split':sample['split']})
    _,_,sections,_=load_data(sample['split'])
    index=BM25(sections,config['bm25_k1'],config['bm25_b'])
    for q in sample['questions']:
        path=out/(q['question_id']+'.json')
        row=read(path) if path.exists() else None
        if args.answers_only and not row:
            raise ValueError('Run retrieval first; missing '+str(path))
        if not row:
            history,truncated=retain_history(q['history'],runner.tokenizer,config['history_tokens'])
            rewrite=runner.generate(build_messages(config['rewrite_instruction'],q['question'],history),config['max_rewrite_tokens'])
            if not rewrite['text']:
                raise ValueError('Empty rewrite: record and investigate on development data; no hidden fallback.')
            queries={'latest':q['question'],'history':history+'\nuser: '+q['question'],'rewrite':rewrite['text']}
            ranked={s:index.search(queries[s]) for s in STRATEGIES}
            row={'question_id':q['question_id'],'dialogue_id':q['dialogue_id'],'turn_id':q['turn_id'],
                'original_question':q['question'],'history_used':history,'history_truncated':truncated,
                'queries':queries,'rewrite_generation':rewrite,'retrieval':ranked,
                'metrics':{s:score(ranked[s],q['evaluation']['gold_sections']) for s in STRATEGIES},'answers':{}}
            dump(path,row)
        if not args.retrieval_only and q['answer_selected']:
            for strategy in STRATEGIES:
                # One fixed passage list reused for the with/without-history pair.
                passages=[runner.tokenizer.decode(runner.tokenizer.encode(p['text'],add_special_tokens=False)
                          [:config['section_tokens']],skip_special_tokens=True) for p in row['retrieval'][strategy][:5]]
                for with_history in (False,True):
                    condition=strategy+('_with_history' if with_history else '_without_history')
                    if condition in row['answers']:
                        continue
                    messages=build_messages(config['answer_instruction'],q['question'],
                         row['history_used'] if with_history else '',passages)
                    row['answers'][condition]=runner.generate(messages,config['max_answer_tokens'])
                    dump(path,row)
        print(q['question_id'], 'retrieval saved;',len(row['answers']),'answers saved',flush=True)
    print('Completed. Persist the whole run folder and pip freeze output before ending your GPU session.')

def ci(values,n,seed):
    rng=random.Random(seed)
    values=list(values)
    if not values:
        raise ValueError('No paired observations')
    estimates=sorted(statistics.mean(rng.choices(values,k=len(values))) for _ in range(n))
    return {'mean':statistics.mean(values),'ci95':[estimates[int(.025*(n-1))],estimates[int(.975*(n-1))]],
            'n_dialogues':len(values)}

def summarize(args):
    sample=read(args.sample);run_dir=Path(args.run)
    manifest=read(run_dir/'manifest.json');config=manifest['identity']['config']
    if digest(sample)!=manifest['identity']['sample_sha256']:
        raise ValueError('Sample does not match run manifest')
    rows=[read(run_dir/(q['question_id']+'.json')) for q in sample['questions']]
    result={'split':sample['split'],'n':len(rows),
        'retrieval':{s:means([r['metrics'][s] for r in rows]) for s in STRATEGIES},
        'paired_differences':{},'history_truncated_questions':sum(r['history_truncated'] for r in rows),
        'generated_answers':sum(len(r['answers']) for r in rows)}
    for other in ('latest','history'):
        result['paired_differences']['rewrite_minus_'+other]={m:ci(
            [r['metrics']['rewrite'][m]-r['metrics'][other][m] for r in rows],
            config['bootstrap_samples'],config['seed']) for m in METRICS}
    dump(run_dir/'retrieval_summary.json',result)
    print(json.dumps(result,indent=2))

def export_ratings(args):
    sample=read(args.sample);run_dir=Path(args.run);out=Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise ValueError('Rating folder already contains files; use a new output directory')
    items=[];key=[]
    for q in sample['questions']:
        if not q['human_selected']:
            continue
        row=read(run_dir/(q['question_id']+'.json'))
        if len(row['answers'])!=6:
            raise ValueError('Need all six answers for '+q['question_id'])
        for condition,answer in row['answers'].items():
            messages=json.loads(answer['messages'][1]['content'])
            items.append({'question_id':q['question_id'],'question':q['question'],
                'full_prior_conversation':q['history'],'reference_answer':q['evaluation']['reference_answer'],
                'gold_section_keys':q['evaluation']['gold_sections'],
                'supplied_passages':messages['retrieved_passages'],'answer':answer['text'],
                '_condition':condition})
    random.Random(sample['seed']+3).shuffle(items)
    for i,item in enumerate(items):
        rid=f'r{i:04d}'
        key.append({'rating_id':rid,'question_id':item['question_id'],'condition':item.pop('_condition')})
        item['rating_id']=rid
    _,_,sections,_=load_data(sample['split'])
    section_map={tuple(s['key']):s['text'] for s in sections}
    for item in items:
        item['gold_evidence']=[section_map[tuple(k)] for k in item['gold_section_keys']]
    dump(out/'review_items.json',items)
    dump(out/'PRIVATE_condition_key.json',key)
    for reviewer in ('divyashilpa','vinothini'):
        with (out/(reviewer+'_ratings.csv')).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=['rating_id','correctness_0_1_2','faithful_0_1','notes'])
            writer.writeheader()
            for item in items:writer.writerow({'rating_id':item['rating_id']})
    print(f'Exported {len(items)} outputs per reviewer. Share review_items.json and blank ratings CSVs; keep PRIVATE_condition_key.json hidden.')

def kappa(a,b,ordinal=False):
    k=3 if ordinal else 2
    weight=lambda x,y: ((x-y)/(k-1))**2 if ordinal else float(x!=y)
    observed=statistics.mean(weight(x,y) for x,y in zip(a,b))
    ca,cb=collections.Counter(a),collections.Counter(b);n=len(a)
    expected=sum(ca[x]*cb[y]/n**2*weight(x,y) for x in range(k) for y in range(k))
    return None if expected==0 else 1-observed/expected

def analyze_ratings(args):
    key=read(Path(args.ratings)/'PRIVATE_condition_key.json')
    expected={r['rating_id'] for r in key}
    ratings=[]
    for filename in ('divyashilpa_ratings.csv','vinothini_ratings.csv'):
        with (Path(args.ratings)/filename).open(newline='') as f:rows=list(csv.DictReader(f))
        if len(rows)!=len(expected) or {r['rating_id'] for r in rows}!=expected:
            raise ValueError('Missing/duplicate/unknown rating IDs in '+filename)
        converted={}
        for r in rows:
            c=int(r['correctness_0_1_2']);v=int(r['faithful_0_1'])
            if c not in (0,1,2) or v not in (0,1):raise ValueError('Invalid rating')
            converted[r['rating_id']]=(c,v)
        ratings.append(converted)
    ids=sorted(expected)
    result={'n_outputs':len(ids),'correctness_weighted_kappa':kappa(
        [ratings[0][i][0] for i in ids],[ratings[1][i][0] for i in ids],True),
        'faithfulness_kappa':kappa([ratings[0][i][1] for i in ids],[ratings[1][i][1] for i in ids]),
        'aggregation':'mean of the two independent ratings, before any adjudication',
        'conditions':{},'paired_correctness':{}}
    per_question=collections.defaultdict(dict)
    for r in key:
        pair=[rating[r['rating_id']] for rating in ratings]
        per_question[r['question_id']][r['condition']]=tuple(statistics.mean(x[j] for x in pair) for j in (0,1))
    conditions=sorted(next(iter(per_question.values())))
    for c in conditions:
        result['conditions'][c]={'correctness_mean':statistics.mean(q[c][0] for q in per_question.values()),
                                'faithfulness_rate':statistics.mean(q[c][1] for q in per_question.values())}
    gains={}
    for history in ('without_history','with_history'):
        gains[history]=[q['rewrite_'+history][0]-q['latest_'+history][0] for q in per_question.values()]
        result['paired_correctness']['rewrite_minus_latest_'+history]=ci(gains[history],2000,5150)
    result['paired_correctness']['gain_without_minus_gain_with']=ci(
        [a-b for a,b in zip(gains['without_history'],gains['with_history'])],2000,5150)
    dump(Path(args.ratings)/'human_analysis.json',result)
    print(json.dumps(result,indent=2))

def doctor():
    result={'python':sys.version,'cuda_test':'not run','gpu_path_available':False}
    try:
        import torch
        result['torch']=torch.__version__;result['gpu_path_available']=torch.cuda.is_available()
        result['cuda_test']='CUDA available' if result['gpu_path_available'] else 'CUDA unavailable'
        if result['gpu_path_available']:result['gpu']=torch.cuda.get_device_name(0)
    except ImportError:
        result['cuda_test']='PyTorch not installed'
    print(json.dumps(result,indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    sub.add_parser('download');sub.add_parser('doctor')
    b=sub.add_parser('baseline');b.add_argument('--n',type=int,default=50);b.add_argument('--seed',type=int,default=5150)
    b.add_argument('--out',default='results/fresh_baseline.json')
    a=sub.add_parser('prepare');a.add_argument('--split',choices=['train','validation'],default='train')
    a.add_argument('--n',type=int,default=10);a.add_argument('--seed',type=int,default=5150)
    a.add_argument('--solution-only',action='store_true');a.add_argument('--out',required=True)
    r=sub.add_parser('run');r.add_argument('--sample',required=True);r.add_argument('--config',default='config.json')
    r.add_argument('--out',required=True);r.add_argument('--retrieval-only',action='store_true');r.add_argument('--answers-only',action='store_true')
    s=sub.add_parser('summarize');s.add_argument('--sample',required=True);s.add_argument('--run',required=True)
    e=sub.add_parser('export-ratings');e.add_argument('--sample',required=True);e.add_argument('--run',required=True);e.add_argument('--out',required=True)
    h=sub.add_parser('analyze-ratings');h.add_argument('--ratings',required=True)
    args=p.parse_args()
    functions={'baseline':baseline,'prepare':prepare,'run':run,'summarize':summarize,
               'export-ratings':export_ratings,'analyze-ratings':analyze_ratings}
    if args.command=='download':print(download())
    elif args.command=='doctor':doctor()
    else:functions[args.command](args)

if __name__=='__main__':
    main()

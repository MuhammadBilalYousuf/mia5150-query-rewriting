"""Meaningful CPU checks. Any artificial model outputs stay in temporary folders."""
import argparse
import contextlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import experiment as e

class TokenizerStub:
    def encode(self,text,**kwargs): return text.split()
    def decode(self,tokens,**kwargs): return ' '.join(tokens)

class GeneratorStub:
    """Tests control flow only. This is not an LLM and produces no research results."""
    def __init__(self,config):
        self.revision='SYNTHETIC_TEST_ONLY';self.tokenizer=TokenizerStub()
        self.metadata={'status':'SYNTHETIC_TEST_ONLY'}
    def generate(self,messages,limit):
        payload=json.loads(messages[1]['content'])
        assert 'reference_answer' not in payload and 'evaluation' not in payload
        return {'text':'SYNTHETIC_TEST_ONLY','messages':messages,'seconds':0.0}

class Checks(unittest.TestCase):
    def test_metrics_with_multiple_gold_sections(self):
        # One of two gold sections is at rank 2: recall .5, hit 1, reciprocal rank .5.
        r=[{'key':['d','doc','wrong']},{'key':['d','doc','a']}]
        m=e.score(r,[['d','doc','a'],['d','doc','b']])
        self.assertEqual(m['recall5'],.5);self.assertEqual(m['hit5'],1)
        self.assertEqual(m['mrr10'],.5)
        self.assertAlmostEqual(m['ndcg5'],(1/math.log2(3))/(1+1/math.log2(3)))

    def test_rank6_is_not_top5(self):
        r=[{'key':['d','doc',str(i)]} for i in range(10)]
        m=e.score(r,[['d','doc','5']])
        self.assertEqual(m['recall5'],0);self.assertEqual(m['hit5'],0)
        self.assertAlmostEqual(m['mrr10'],1/6)

    def test_empty_query_does_not_invent_retrieval(self):
        index=e.BM25([{'key':['a'],'text':'retirement application'}])
        self.assertEqual(index.search(''),[])

    def test_unique_query_terms_and_stable_ties(self):
        sections=[{'key':[str(i)],'text':'apply online'} for i in range(2)]
        index=e.BM25(sections)
        self.assertEqual(index.search('apply'),index.search('apply apply'))
        self.assertEqual([r['key'] for r in index.search('apply')],[['0'],['1']])

    def test_history_drops_whole_old_turns(self):
        history=[{'role':'user','content':'old words here'},{'role':'assistant','content':'new'}]
        kept,changed=e.retain_history(history,TokenizerStub(),3)
        self.assertEqual(kept,'assistant: new');self.assertTrue(changed)

    def test_prompt_contains_only_explicit_inputs(self):
        messages=e.build_messages('instruction','my question','prior history',['evidence'])
        payload=json.loads(messages[1]['content'])
        self.assertEqual(set(payload),{'original_question','preceding_conversation','retrieved_passages'})
        self.assertNotIn('gold',json.dumps(payload))

    def test_kappa_handles_agreement_and_degenerate_case(self):
        self.assertEqual(e.kappa([0,1,2],[0,1,2],True),1)
        self.assertIsNone(e.kappa([1,1],[1,1]))

    def test_bootstrap_uses_paired_differences(self):
        r=e.ci([.5,.5,.5],100,5150)
        self.assertEqual(r['ci95'],[.5,.5]);self.assertEqual(r['n_dialogues'],3)

    def test_data_and_grounding_integrity(self):
        docs,ds,sections,_=e.load_data('train')
        self.assertEqual(len(sections),13421)
        self.assertEqual(len({tuple(s['key']) for s in sections}),13421)
        qs=e.sample_questions(e.candidates(docs,ds),50,5150)
        self.assertEqual(len({q['dialogue_id'] for q in qs}),50)
        for q in qs:
            domain=q['evaluation']['gold_sections'][0][0]
            original=next(d for d in ds[domain] if d['dial_id']==q['dialogue_id'])
            i=next(i for i,t in enumerate(original['turns']) if t['turn_id']==q['turn_id'])
            self.assertEqual([h['content'] for h in q['history']],
                             [t['utterance'] for t in original['turns'][:i]])
            self.assertEqual(q['question'],original['turns'][i]['utterance'])
            mapped=set()
            for ref in q['evaluation']['references']:
                sec=docs[domain][ref['doc_id']]['spans'][str(ref['id_sp'])]['id_sec']
                mapped.add((domain,ref['doc_id'],str(sec)))
            self.assertEqual(mapped,{tuple(k) for k in q['evaluation']['gold_sections']})

    def test_end_to_end_control_flow_with_stub_only(self):
        # No real-model claims: exercise all six conditions, resume, blinding and analysis.
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            root=Path(tmp)
            section={'key':['d','doc','1'],'text':'evidence apply online'}
            q={'question_id':'q0000','dialogue_id':'dialogue','turn_id':3,
                'question':'Can I apply?','history':[{'role':'user','content':'benefits'}],
                'answer_selected':True,'human_selected':True,
                'evaluation':{'gold_sections':[section['key']],'reference_answer':'GOLD_SECRET'}}
            sample={'split':'train','seed':5150,'questions':[q]}
            e.dump(root/'sample.json',sample);e.dump(root/'config.json',e.read(e.ROOT/'config.json'))
            args=argparse.Namespace(sample=str(root/'sample.json'),config=str(root/'config.json'),
                out=str(root/'run'),retrieval_only=False,answers_only=False)
            with patch.object(e,'Generator',GeneratorStub),patch.object(e,'load_data',return_value=({}, {},[section],{})):
                e.run(args)
                path=root/'run/q0000.json';before=path.read_text()
                e.run(args);self.assertEqual(before,path.read_text())
                row=e.read(path);self.assertEqual(len(row['answers']),6)
                for strategy in e.STRATEGIES:
                    a=json.loads(row['answers'][strategy+'_with_history']['messages'][1]['content'])
                    b=json.loads(row['answers'][strategy+'_without_history']['messages'][1]['content'])
                    self.assertEqual(a['retrieved_passages'],b['retrieved_passages'])
                    self.assertEqual(a['original_question'],q['question'])
                    self.assertNotIn('GOLD_SECRET',json.dumps(a))
                e.export_ratings(argparse.Namespace(sample=str(root/'sample.json'),run=str(root/'run'),out=str(root/'ratings')))
                review=e.read(root/'ratings/review_items.json')
                self.assertEqual(len(review),6)
                self.assertTrue(all('_condition' not in i and 'condition' not in i for i in review))
                for name in ('divyashilpa','vinothini'):
                    p=root/'ratings'/f'{name}_ratings.csv'
                    p.write_text('rating_id,correctness_0_1_2,faithful_0_1,notes\n'+
                                 ''.join(f"{i['rating_id']},2,1,synthetic\n" for i in review))
                e.analyze_ratings(argparse.Namespace(ratings=str(root/'ratings')))
                analysis=e.read(root/'ratings/human_analysis.json')
                self.assertEqual(analysis['paired_correctness']['gain_without_minus_gain_with']['mean'],0)

if __name__=='__main__':unittest.main(verbosity=2)

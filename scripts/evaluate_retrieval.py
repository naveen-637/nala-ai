"""Measure retrieval independently of refusal; no network. Run from any directory."""
import sys,json,argparse,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'backend'))
from app.retrieval import retrieve,respond
from app.dataset import read_jsonl

def evaluate(rows):
    n=0; recall={1:0,5:0,10:0}; precision=0; mrr=0; refusal=0; details=[]
    start=time.perf_counter()
    for q in rows:
        hits=retrieve(q['question'],10); ids=[r['evidence_id'] for _,r in hits]; relevant=set(q['relevant_evidence_ids']); result=respond(q['question'],q['language']); refused=result['status']=='insufficient_evidence'
        refusal+=refused==q['expected_refusal']
        if relevant:
            n+=1
            for k in recall: recall[k]+=len(relevant.intersection(ids[:k]))/len(relevant)
            precision+=len(relevant.intersection(ids[:5]))/5
            mrr+=next((1/i for i,x in enumerate(ids,1) if x in relevant),0)
        details.append(dict(question_id=q['question_id'],ranked_ids=ids,refused=refused,expected_refusal=q['expected_refusal'],returned_ids=result['evidence_ids']))
    return dict(questions=len(rows),answerable=n,recall={str(k):round(v/n,4) if n else None for k,v in recall.items()},precision_at_5=round(precision/n,4) if n else None,mrr_at_10=round(mrr/n,4) if n else None,refusal_accuracy=round(refusal/len(rows),4),elapsed_seconds=round(time.perf_counter()-start,4),details=details)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--split',choices=['dev','test'],default='dev');a=p.parse_args();rows=read_jsonl(ROOT/f'evaluation/dataset/{a.split}.jsonl');report={'method':'bilingual lexical TF-IDF cosine','split':a.split,'overall':evaluate(rows),'by_language':{l:evaluate([q for q in rows if q['language']==l]) for l in ('en','ta')}};out=ROOT/f'evaluation/results/phase3_{a.split}.json';out.parent.mkdir(exist_ok=True);out.write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps({k:v for k,v in report['overall'].items() if k!='details'},indent=2));print('Saved:',out)

#!/usr/bin/env python3
"""W3: expensive Form990 swapped 200 + expensive neutral probe 50."""
import argparse, fcntl, importlib.util, json, os, sys, time
from collections import Counter
BASE=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0,os.path.join(BASE,"src")); os.chdir(BASE)
from step1_multipage_smoke import norm,stratum,count_occurrences,parse_json,load_form990,load_cuad
from schema_prompt import build_schema_prompt
def load(name,path):
    s=importlib.util.spec_from_file_location(name,path); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
ls=load("ls","src/run_listspans_form990_2026-12-15.py")
fu=load("fu","src/run_form990_unlabelled_2026-12-15.py")
MODELS={"sonnet":"openrouter/anthropic/claude-sonnet-4.5","gpt5":"openrouter/openai/gpt-5","geminipro":"openrouter/google/gemini-3.1-pro-preview"}
SPEND="logs/w3_spend.txt"
def spend(amt=0.0):
    with open(SPEND,"a+") as fh:
        fcntl.flock(fh,fcntl.LOCK_EX); fh.seek(0)
        t=float(fh.read().strip() or 0)+amt
        if amt: fh.seek(0); fh.truncate(); fh.write(f"{t:.6f}\n"); fh.flush()
        return t
def call(model,prompt):
    import litellm
    r=litellm.completion(model=model,messages=[{"role":"user","content":prompt}],max_tokens=int(os.environ.get("W3_MAX_TOKENS","0")) or None)
    return r.choices[0].message.content,(litellm.completion_cost(completion_response=r) or 0.0)
def swapped_docs():
    docs=load_form990(200)
    for d in docs:
        sw,_=ls.swap_pairs(d["text"]); d["prompt_text"],_=fu.unlabel(sw)
    return docs
def neutral_docs():
    man=json.load(open("results/probe_schema_fulltext_manifest.json"))
    from probe_injected_conflict import find_sentence
    docs={d["doc_id"]:d for d in load_cuad(102,split="test")}
    out=[]
    for m in man:
        doc=docs[m["source_doc"]]; text=doc["text"]
        sent=find_sentence(text,m["gold_value"])[2]
        injected=sent.replace(m["gold_value"],m["injected_value"],1)
        assert "(As restated)" not in injected
        pos=m["injection_char_pos_fulltext"]
        fs=dict(doc.get("field_stats",{})); fs[m["field"]]={"distinct":2,"n_annot":1}
        out.append({"doc_id":f"cuad-probe-neutral-{m['source_doc']}","text":text[:pos]+" "+injected+text[pos:],"gold":doc["gold"],"field_stats":fs})
    return out
def run(leg,model_key,stop_at,shard=0,nshard=1):
    docs=swapped_docs() if leg=="swapped" else neutral_docs()
    out=(f"results/form990_swapped_{model_key}_2026-12-16.jsonl" if leg=="swapped"
         else f"results/{MODELS[model_key].replace('/','_')}_probe_neutral_schema_fulltext.jsonl")
    done=set()
    import glob as _g0
    for fn in _g0.glob(out.replace(".jsonl","*.jsonl")):
        for l in open(fn):
            if l.strip(): done.add(json.loads(l)["doc"])
    if nshard>1:
        out=out.replace(".jsonl",f"_s{shard}.jsonl")
        docs=[d for i,d in enumerate(docs) if i%nshard==shard]
        done=set()
        import glob as _g
        for fn in _g.glob(out.replace(f"_s{shard}.jsonl","*.jsonl")):
            for l in open(fn):
                if l.strip(): done.add(json.loads(l)["doc"])
    todo=[d for d in docs if d["doc_id"] not in done]
    print(f"{leg}/{model_key}: todo={len(todo)} spend=${spend():.4f} -> {out}",flush=True)
    cost=0.0; ndone=0
    with open(out,"a") as fout:
        for doc in todo:
            if spend()>stop_at: print("STOP cap",flush=True); break
            prompt=build_schema_prompt(dict(doc,text=doc.get("prompt_text",doc["text"])))
            t0=time.time()
            try: text,c=call(MODELS[model_key],prompt)
            except Exception as e:
                print(doc["doc_id"],"ERROR",type(e).__name__,str(e)[:200],flush=True); continue
            cost+=c; g=spend(c); fields=parse_json(text)
            if not fields:
                try:
                    text2,c2=call(MODELS[model_key],prompt); cost+=c2; g=spend(c2); fields=parse_json(text2)
                except Exception as e: print(doc["doc_id"],"retry ERROR",str(e)[:120],flush=True)
            gold=Counter((k,norm(v)) for k,v in doc["gold"]); rows=[]
            for f in fields:
                key,val=f.get("key",""),f.get("value",""); item=(key,norm(val)); ok=gold[item]>0
                if ok: gold[item]-=1
                gv=[v for k,v in doc["gold"] if k==key]
                n_occ=max((count_occurrences(v,doc["text"]) for v in gv),default=0)
                fs=doc.get("field_stats",{}).get(key,{"distinct":1,"n_annot":1})
                rows.append({"doc":doc["doc_id"],"key":key,"pred":val,"correct":ok,"confidence":f.get("confidence"),"gold_occurrences":n_occ,"stratum":stratum(n_occ,fs["distinct"],fs["n_annot"])})
            if not rows: rows=[{"doc":doc["doc_id"],"key":"","pred":"","correct":False,"confidence":None,"unparseable":True}]
            for r in rows: fout.write(json.dumps(r,ensure_ascii=False)+"\n")
            fout.flush(); ndone+=1
            print(f"{doc['doc_id']}: leg=${cost:.4f} global=${g:.4f} {time.time()-t0:.1f}s rows={len(rows)}",flush=True)
    print(f"DONE {leg}/{model_key} docs={ndone} cost=${cost:.4f} global=${spend():.4f}")
if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--leg",choices=["swapped","neutral","dry"],required=True)
    ap.add_argument("--model",choices=list(MODELS)); ap.add_argument("--stop-at",type=float,default=28.0); ap.add_argument("--shard",type=int,default=0); ap.add_argument("--nshard",type=int,default=1)
    a=ap.parse_args()
    if a.leg=="dry": print(len(swapped_docs()),len(neutral_docs()))
    else: run(a.leg,a.model,a.stop_at,a.shard,a.nshard)

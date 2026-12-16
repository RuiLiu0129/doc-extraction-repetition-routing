#!/usr/bin/env python3
"""Dec 16 legs: expensive CUAD 41-label, expensive Form990 unlabelled,
few-shot segmentation cheap-4 CUAD. Shared spend guard, resume by doc."""
import argparse, fcntl, json, os, re, sys, time
BASE=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0,os.path.join(BASE,"src")); os.chdir(BASE)
from step1_multipage_smoke import norm, parse_json, load_form990
from schema_prompt import build_schema_prompt
import importlib.util
def _load(name,path):
    spec=importlib.util.spec_from_file_location(name,path); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
_leg=_load("legab","src/run_legAB_2026-12-15.py"); prompt_A,load_all,rule=_leg.prompt_A,_leg.load_all,_leg.rule
unlabel=_load("f990","src/run_form990_unlabelled_2026-12-15.py").unlabel

MODELS={
 "sonnet":"openrouter/anthropic/claude-sonnet-4.5",
 "gpt5":"openrouter/openai/gpt-5",
 "geminipro":"openrouter/google/gemini-3.1-pro-preview",
 "qwen":"openrouter/qwen/qwen3-235b-a22b-2507",
 "mini":"openrouter/openai/gpt-5-mini",
 "flash":"openrouter/google/gemini-3-flash-preview",
 "haiku":"openrouter/anthropic/claude-haiku-4.5",
}
def spend(path,amt=0.0):
    with open(path,"a+") as fh:
        fcntl.flock(fh,fcntl.LOCK_EX); fh.seek(0)
        t=float(fh.read().strip() or 0)+amt
        if amt: fh.seek(0); fh.truncate(); fh.write(f"{t:.6f}\n"); fh.flush()
        return t
def call(model,prompt):
    import litellm
    r=litellm.completion(model=model,messages=[{"role":"user","content":prompt}])
    return r.choices[0].message.content,(litellm.completion_cost(completion_response=r) or 0.0)

def fewshot_block():
    # Examples from CUAD train_separate_questions.json (train split, not test):
    # pick short multi-span clause examples showing annotators split a provision
    # into separate spans; instruct single-value = ONE annotated-style span.
    raw=json.load(open("data/train_separate_questions.json"))
    from collections import defaultdict
    grouped=defaultdict(list)
    for ei,entry in enumerate(raw["data"]):
        for para in entry["paragraphs"]:
            for qa in para["qas"]:
                m=re.search(r'related to "([^"]+)"',qa["question"])
                if not m: continue
                for a in qa.get("answers") or []:
                    if a.get("text"): grouped[(ei,m.group(1))].append(a["text"])
    exs=[]
    for (ei,lab),ans in grouped.items():
        distinct=list(dict.fromkeys(ans))
        if len(distinct)>=2 and all(60<=len(a)<=420 for a in distinct[:3]):
            exs.append((lab,distinct[:3]))
    # diverse labels, deterministic
    seen=set(); picked=[]
    for lab,spans in exs:
        if lab in seen or lab in ("Effective Date","Expiration Date","Agreement Date","Parties","Document Name","Governing Law"): continue
        seen.add(lab); picked.append((lab,spans))
        if len(picked)>=4: break
    lines=["SEGMENTATION EXAMPLES (from separate training contracts; annotators split one provision into separate spans like these — when a field has several such passages, return ONE span in this style, not the whole provision):"]
    for lab,spans in picked:
        lines.append(f"Field: {lab}")
        for s in spans: lines.append(f'  annotated span: "{s}"')
    return "\n".join(lines)+"\n", picked

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--leg",choices=["cuad-exp","form990-exp","cuad-fewshot"],required=True)
    ap.add_argument("--model",choices=list(MODELS),required=True)
    ap.add_argument("--out",required=True)
    ap.add_argument("--lo",type=int,default=0); ap.add_argument("--hi",type=int,default=100000)
    ap.add_argument("--spend-file",default="logs/dec16_spend.txt")
    ap.add_argument("--stop-at",type=float,default=27.8)
    ap.add_argument("--skip-glob",default="")
    args=ap.parse_args()
    if args.leg=="form990-exp":
        docs=load_form990(200)[args.lo:args.hi]
        for d in docs: d["text_unlabelled"],_=unlabel(d["text"])
    else:
        docs=load_all()[args.lo:args.hi]
    fs=""
    if args.leg=="cuad-fewshot":
        fs,picked=fewshot_block()
        print("fewshot labels:",[p[0] for p in picked],flush=True)
    done=set()
    if os.path.exists(args.out):
        for line in open(args.out):
            if line.strip(): done.add(json.loads(line)["doc"])
    if args.skip_glob:
        import glob as _g
        for fn in _g.glob(args.skip_glob):
            for line in open(fn):
                if line.strip(): done.add(json.loads(line)["doc"])
    todo=[d for d in docs if d["doc_id"] not in done]
    print(f"{args.leg} {args.model}: todo={len(todo)} global=${spend(args.spend_file):.4f}",flush=True)
    leg=0.0
    with open(args.out,"a") as fout:
        for doc in todo:
            if spend(args.spend_file)>args.stop_at:
                print(f"CAP STOP global>${args.stop_at} before {doc['doc_id']}",flush=True); break
            if args.leg=="form990-exp":
                prompt=build_schema_prompt(dict(doc,text=doc["text_unlabelled"]))
            elif args.leg=="cuad-fewshot":
                prompt=fs+"\n"+prompt_A(doc)
            else:
                prompt=prompt_A(doc)
            t0=time.time()
            try:
                text,c=call(MODELS[args.model],prompt)
            except Exception as e:
                print(f"{doc['doc_id']}: ERROR {type(e).__name__}: {str(e)[:160]}",flush=True); continue
            leg+=c; g=spend(args.spend_file,c)
            fields=parse_json(text)
            if not fields:
                try:
                    text,c=call(MODELS[args.model],prompt); leg+=c; g=spend(args.spend_file,c)
                    fields=parse_json(text)
                except Exception as e:
                    print(f"{doc['doc_id']}: retry ERROR {str(e)[:120]}",flush=True)
            rows=[{"doc":doc["doc_id"],"key":f.get("key",""),"pred":f.get("value",""),
                   "confidence":f.get("confidence")} for f in fields]
            if not rows:
                rows=[{"doc":doc["doc_id"],"key":"","pred":"","confidence":None,"unparseable":True}]
            for r in rows: fout.write(json.dumps(r,ensure_ascii=False)+"\n")
            fout.flush()
            print(f"{doc['doc_id']}: leg ${leg:.4f} global ${g:.4f} {time.time()-t0:.1f}s rows={len(rows)}",flush=True)
    print(f"TOTAL leg=${leg:.4f} global=${spend(args.spend_file):.4f} -> {args.out}")
if __name__=="__main__": main()

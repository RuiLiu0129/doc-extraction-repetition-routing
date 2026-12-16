#!/usr/bin/env python3
"""Dec 16 analysis: expensive CUAD41, fewshot cheap, expensive Form990."""
import glob, importlib.util, json, os, re, sys
from collections import Counter, defaultdict
BASE=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(BASE); sys.path.insert(0,os.path.join(BASE,"src"))
spec=importlib.util.spec_from_file_location("ab","src/run_legAB_2026-12-15.py")
ab=importlib.util.module_from_spec(spec); spec.loader.exec_module(ab)
from step1_multipage_smoke import norm, stratum, count_occurrences
def toks(s): return set(re.findall(r"[a-z0-9]+",str(s).lower()))
def jac(a,b):
    A,B=toks(a),toks(b); return len(A&B)/len(A|B) if A and B else 0
docs=ab.load_all(); gold={}; strat={}; allans={}
for d in docs:
    for lab,val in d["gold"]:
        k=(d["doc_id"],lab); gold[k]=val; allans[k]=d["all_answers"].get(lab,[val])
        strat[k]=stratum(count_occurrences(val,d["text"]),len({norm(v) for v in allans[k]}),len(allans[k]))
allk=list(gold)
clean=[k for k in allk if strat[k]=="repeated-conflicting" and k[1] not in ("Parties","Effective Date")]
clean_labels=sorted({k[1] for k in clean})
subsets={"all":allk,"clean_multi367":clean,
 "single_same_labels":[k for k in allk if strat[k]=="single" and k[1] in clean_labels],
 "single":[k for k in allk if strat[k]=="single"]}
def load(pattern):
    rows={}
    for fn in sorted(glob.glob(pattern)):
        for line in open(fn):
            if line.strip():
                r=json.loads(line); rows.setdefault((r["doc"],r["key"]),r)
    return rows
def score_cuad(pred,keys):
    att=tp_set=tp_jac=0
    for k in keys:
        r=pred.get(k)
        if r is None or not str(r.get("pred","")).strip(): continue
        att+=1; p=str(r["pred"])
        tp_set+=any(norm(p)==norm(c) for c in allans[k])
        # official-style: Jaccard>=0.5 any span; Parties containment
        hit=any(jac(p,c)>=0.5 for c in allans[k])
        if k[1]=="Parties": hit=hit or any(norm(c) and norm(c) in norm(p) for c in allans[k])
        tp_jac+=hit
    g=len(keys)
    f=lambda tp: round(2*tp/(att+g),4) if att+g else 0
    return {"n_gold":g,"attempted":att,"set_exact_tp":tp_set,"set_exact_f1":f(tp_set),
            "official_jaccard_tp":tp_jac,"official_jaccard_f1":f(tp_jac)}
result={"cuad":{},"form990":{}}
cuad_files={m:f"results/dec16_cuad41_{m}*.jsonl" for m in ("sonnet","gpt5","geminipro")}
cuad_files.update({f"fewshot_{m}":f"results/dec16_fewshot_{m}*.jsonl" for m in ("qwen","mini","flash","haiku")})
cuad_files.update({f"zeroshot_{m}":f"results/legA_fulllabel_{m}*.jsonl" for m in ("qwen","mini","flash","haiku")})
for name,pat in cuad_files.items():
    pred=load(pat)
    if not pred: continue
    result["cuad"][name]={s:score_cuad(pred,ks) for s,ks in subsets.items()}
    result["cuad"][name]["docs_seen"]=len({d for d,_ in pred})
    c=result["cuad"][name]
    print(name,"docs",c["docs_seen"],"multi set",c["clean_multi367"]["set_exact_f1"],
          "single set",c["single_same_labels"]["set_exact_f1"],
          "multi jac",c["clean_multi367"]["official_jaccard_f1"],
          "single jac",c["single_same_labels"]["official_jaccard_f1"])
# Form 990
COMPETING={
 "contributions_and_grants_current_year":"8 Contributions and grants (Part VIII, line 1h) prior year",
 "program_service_revenue_current_year":"9 Program service revenue (Part VIII, line 2g) prior year",
 "total_revenue_current_year":"12 Total revenue (add lines 8 through 11) prior year",
 "total_expenses_current_year":"18 Total expenses (add lines 13-17) prior year",
 "total_assets_end_of_year":"20 Total assets (Part X, line 16) beginning of year",
 "total_liabilities_end_of_year":"21 Total liabilities (Part X, line 26) beginning of year",
 "net_assets_end_of_year":"22 Net assets or fund balances (Part X, line 32) beginning of year"}
fdocs=[json.loads(l) for l in open("data/form990/docs.jsonl")]
fgold={d["doc_id"]:dict(d["gold"]) for d in fdocs}
fstats={d["doc_id"]:d["field_stats"] for d in fdocs}
competing={}
for d in fdocs:
    lines={}
    for line in d["text"].split("\n"):
        if ": " in line:
            k,v=line.split(": ",1); lines.setdefault(k,v)
    for field,label in COMPETING.items():
        if label in lines: competing[(d["doc_id"],field)]=lines[label]
def score_f990(pattern):
    pred=load(pattern); docset={d for d,_ in pred}
    by=defaultdict(lambda:[0,0,0]) # stratum tp, att, gold
    for doc in docset:
        for key,val in fgold[doc].items():
            fs=fstats[doc].get(key,{"distinct":1,"n_annot":1})
            s=stratum(2 if fs["distinct"]>1 else 1,fs["distinct"],fs["n_annot"])
            by[s][2]+=1; by["all"][2]+=1
    prior=elig=0
    for (doc,key),r in pred.items():
        if key not in fgold.get(doc,{}): continue
        fs=fstats[doc].get(key,{"distinct":1,"n_annot":1})
        s=stratum(2 if fs["distinct"]>1 else 1,fs["distinct"],fs["n_annot"])
        if not str(r.get("pred","")).strip(): continue
        by[s][1]+=1; by["all"][1]+=1
        ok=norm(r["pred"])==norm(fgold[doc][key])
        by[s][0]+=ok; by["all"][0]+=ok
        cv=competing.get((doc,key))
        if cv is not None and norm(cv)!=norm(fgold[doc][key]):
            elig+=1; prior+=norm(r["pred"])==norm(cv)
    out={"docs_seen":len(docset),"prior_picks":prior,"prior_eligible":elig,
         "prior_pick_rate":round(prior/elig,4) if elig else None}
    for s,(tp,att,g) in by.items():
        out[s]={"tp":tp,"attempted":att,"gold":g,"f1":round(2*tp/(att+g),4) if att+g else 0}
    return out
for m in ("sonnet","gpt5","geminipro"):
    pat=f"results/dec16_form990_unlabelled_{m}*.jsonl"
    if glob.glob(pat):
        result["form990"][m]=score_f990(pat)
        s=result["form990"][m]
        print("f990",m,"docs",s["docs_seen"],s.get("repeated-conflicting"),"prior",s["prior_picks"],"/",s["prior_eligible"])
json.dump(result,open("results/dec16_analyses.json","w"),indent=1)
print("wrote results/dec16_analyses.json")

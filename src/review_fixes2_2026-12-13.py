#!/usr/bin/env python3
"""Second offline batch for external reviews W1/W4/W5/W6/W8/W10. $0."""
import importlib.util, json, os, re, sys
from collections import Counter, defaultdict
os.environ.setdefault("HF_HUB_OFFLINE","1"); os.environ.setdefault("HF_DATASETS_OFFLINE","1")
BASE=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0,os.path.join(BASE,"src")); os.chdir(BASE)
import numpy as np
spec=importlib.util.spec_from_file_location("off",os.path.join(BASE,"src","offline_analyses_schema_2026-12-13.py"))
off=importlib.util.module_from_spec(spec); spec.loader.exec_module(off)
from step1_multipage_smoke import norm, CUAD_SHORT_LABELS
out={}
data={n:off.DS(n) for n in off.DATASETS}; data["kleister"].add_alias_sonnet()

# --- W10 doc length stats (chars + approx words) ---
dl={}
for n,ds in data.items():
    chars=np.array([len(d["text"]) for d in ds.docs]); words=np.array([len(d["text"].split()) for d in ds.docs])
    dl[n]={"chars_median":float(np.median(chars)),"chars_mean":float(chars.mean()),
           "chars_p90":float(np.percentile(chars,90)),"chars_max":int(chars.max()),
           "words_median":float(np.median(words)),"gold_per_doc_mean":ds.ngold/len(ds.docs)}
    print("doclen",n,dl[n])
out["doc_lengths"]=dl

# --- W1 CUAD overlap (token Jaccard >=0.5, CUAD-style) + any-annotated overall ---
raw=json.load(open("data/test.json")); all_ans={}
for i,entry in enumerate(raw["data"][:102]):
    for para in entry["paragraphs"]:
        for qa in para["qas"]:
            mm=re.search(r'related to "([^"]+)"',qa["question"])
            if not mm or mm.group(1) not in CUAD_SHORT_LABELS: continue
            vals=[a["text"] for a in qa.get("answers") or [] if a.get("text")]
            if vals: all_ans.setdefault((f"cuad-test-{i}",mm.group(1)),[]).extend(vals)
def toks(s): return set(re.findall(r"[a-z0-9]+",str(s).lower()))
def jac(a,b):
    A,B=toks(a),toks(b)
    return len(A&B)/len(A|B) if A and B else 0.0
cuad=data["cuad"]; ov={}
for m in off.MODELS:
    rows=cuad.raw[m]
    for mode in ("jaccard_gold","jaccard_any","any_annotated_exact"):
        gold={k:list(v) for k,v in all_ans.items()}
        tp=0
        for r in rows:
            k=(r["doc"],r["key"]); cands=gold.get(k,[])
            if mode=="any_annotated_exact":
                hit=[c for c in cands if norm(r.get("pred",""))==norm(c)]
            elif mode=="jaccard_any":
                hit=[c for c in cands if jac(r.get("pred",""),c)>=0.5]
            else:
                g=cuad.gold_val.get(k); hit=[g] if g and jac(r.get("pred",""),g)>=0.5 and g in cands else []
            if hit:
                tp+=1; gold[k].remove(hit[0])
        ov.setdefault(m,{})[mode]=off.f1(tp,len(rows),cuad.ngold)[2]
    # conflicting-only jaccard_any
    conf=[k for k,s in cuad.gold_stratum.items() if s=="repeated-conflicting"]
    for label,keys in (("conf",conf),("conf_excl",[k for k in conf if k[1]!="Parties"])):
        tp=att=0
        for k in keys:
            r=cuad.pred[m].get(k)
            if r is None: continue
            att+=1
            if any(jac(r.get("pred",""),c)>=0.5 for c in all_ans.get(k,[])): tp+=1
        ov[m][f"jaccard_any_{label}"]=off.f1(tp,att,len(keys))[2]
    print("overlap",m,{k:round(v,3) for k,v in ov[m].items()})
out["cuad_overlap"]=ov

# --- W4 threshold transfer: T chosen on A (cheapest cascade >= best expensive on A
#     for a fixed pair flash->sonnet / qwen->sonnet), applied to B ---
def cascade_pred(ds,cheap,exp,T):
    final={}
    for d in ds.doc_ids:
        crows=ds.by_doc[cheap].get(d,{}); erows=ds.by_doc[exp].get(d,{})
        mc=min((off.conf_of(r) for r in crows.values()),default=None)
        chosen=dict(crows)
        if mc is None or mc<T:
            for k,er in erows.items():
                cr=crows.get(k)
                if cr is None or off.conf_of(cr)<T: chosen[k]=er
        for k,r in chosen.items(): final[(d,k)]=r
    return final
def casc_point(ds_name,cheap,exp,T):
    ds=data[ds_name]; pred=cascade_pred(ds,cheap,exp,T)
    f=ds.score(pred)["f1"]
    nesc=sum(1 for d in ds.doc_ids if not ds.by_doc[cheap].get(d) or
             min(off.conf_of(r) for r in ds.by_doc[cheap][d].values())<T)
    esc=nesc/len(ds.doc_ids)
    cost=off.CPD[(ds_name,cheap)]+esc*off.CPD[(ds_name,exp)]
    return f,esc,cost
tt={}
for cheap,exp in (("qwen","sonnet"),("flash","sonnet")):
    for A in off.DATASETS:
        best_exp=max(data[A].score(data[A].pred[m])["f1"] for m in off.EXPENSIVE)
        chosen=None
        for T in (80,85,90,95,100):
            f,esc,cost=casc_point(A,cheap,exp,T)
            if f>=best_exp and (chosen is None or cost<chosen[2]): chosen=(T,f,cost)
        if chosen is None:  # fall back: T with max F1 on A
            cand=[(T,)+casc_point(A,cheap,exp,T) for T in (80,85,90,95,100)]
            T,f,esc,cost=max(cand,key=lambda x:x[1]); chosen=(T,f,cost)
        T=chosen[0]
        for B in off.DATASETS:
            f,esc,cost=casc_point(B,cheap,exp,T)
            tt[f"{cheap}->{exp} T{T} from {A} on {B}"]={"f1":f,"doc_esc":esc,"cost":cost}
            print(f"thresh-transfer {cheap}->{exp} T={T} (from {A}) on {B}: F1={f:.3f} esc={esc:.2f} ${cost:.4f}")
out["threshold_transfer"]=tt

# --- W5 pre-router frontier: oracle-ish no-peek points already in json;
#     report F1/cost of RF no-peek vs cascade at similar cost (from offline json) ---
oj=json.load(open("results/offline_analyses_schema_2026-12-13.json"))
front=[]
for dirn,pairs in oj["prerouting"]["directions"].items():
    for pair,v in pairs.items():
        r=v["routers"].get("rf",{}).get("nopeek")
        if r: front.append({"dir":dirn,"pair":pair,**r,"cheap_f1":v["cheap_f1_test"],"exp_f1":v["exp_f1_test"]})
out["prerouter_rf_nopeek"]=front
need=[x for x in front if x["cheap_f1"]<x["exp_f1"]-0.02]
print(f"prerouter RF nopeek: {len(front)} points, {len(need)} where cheap<exp-0.02, "
      f"of those meets+cheaper: {sum(1 for x in need if x['meets_target'] and x['cheaper_than_expensive'])}")

# --- W8 probe McNemar (paired control vs conflicting, cheap models) ---
from math import comb
manifest=json.load(open("results/probe_injected_conflict_manifest.json"))
probe={}
stems={"mini":"openrouter_openai_gpt-5-mini","haiku":"openrouter_anthropic_claude-haiku-4.5",
       "flash25":"openrouter_google_gemini-2.5-flash","qwen":"openrouter_qwen_qwen3-235b-a22b-2507"}
fields={m["source_doc"]:m["field"] for m in manifest}
for m,stem in stems.items():
    def load(p):
        d={}
        for line in open(p):
            r=json.loads(line); d[(r["doc"],r["key"])]=r
        return d
    ctrl=load(f"results/{stem}_test102.jsonl")
    conf=load(f"results/{stem}_probe_conflicting.jsonl")
    ident=load(f"results/{stem}_probe_identical.jsonl")
    res={}
    for arm,rows,prefix in (("conflicting",conf,"probe-conflicting-"),("identical",ident,"probe-identical-")):
        b=c=0; n=0
        for doc,field in fields.items():
            a=ctrl.get((doc,field)); bb=rows.get((prefix+doc,field))
            if a is None or bb is None: continue
            n+=1
            if a["correct"] and not bb["correct"]: b+=1
            if bb["correct"] and not a["correct"]: c+=1
        nn=b+c
        p=min(1.0,2*sum(comb(nn,i) for i in range(min(b,c)+1))/2**nn) if nn else 1.0
        res[arm]={"n":n,"control_only_correct":b,"arm_only_correct":c,"mcnemar_exact_p":p}
    probe[m]=res; print("probe",m,res)
out["probe_mcnemar"]=probe
print("probe fields",Counter(fields.values()))
pos=[m["injection_char_pos"] for m in manifest]
print("injection pos median",float(np.median(pos)),"range",min(pos),max(pos))

# --- W6/W10 misc audits ---
# confidence distribution share >=90, ==100 per dataset (all models pooled dedup)
cd={}
for n,ds in data.items():
    vals=[off.conf_of(r) for m in off.MODELS for r in ds.pred[m].values()]
    cd[n]={"frac_ge90":float(np.mean([v>=90 for v in vals])),"frac_eq100":float(np.mean([v==100 for v in vals])),
           "frac_lt80":float(np.mean([v<80 for v in vals]))}
print("conf dist",cd); out["conf_dist"]=cd
# human T80 numbers
hum={}
for n in off.DATASETS:
    for m in off.MODELS:
        h=oj["human"][n][m]["field"]["80"]
        hum[f"{n}/{m}"]={"f1":h["f1"],"rate":h["human_rate"]}
print("human T80 max rate",max(v["rate"] for v in hum.values()))
out["human_t80"]=hum
# haiku EB coverage
rows=[json.loads(l) for l in open("results/openrouter_anthropic_claude-haiku-4.5_extractbench-short_fulltext_schema.jsonl")]
docs=sorted({r["doc"] for r in rows}); print("haiku EB docs",len(docs),"rows",len(rows))
out["haiku_eb_docs"]=len(docs)
# empty predictions / empty gold
for n,ds in data.items():
    eg=sum(1 for v in ds.gold_val.values() if not str(v).strip())
    ep={m:sum(1 for r in ds.raw[m] if not str(r.get("pred","")).strip()) for m in off.MODELS}
    print(n,"empty gold",eg,"empty preds",ep)
# gold zero occurrence: gold value not in text (norm substring)
for n,ds in data.items():
    z=0; tot=0
    for d in ds.docs:
        nt=norm(d["text"])
        for k,v in d["gold"]:
            tot+=1
            if norm(v) and nt.count(norm(v))==0: z+=1
    print(n,"gold zero-occurrence",z,"/",tot)
# cost multiples cheap vs expensive per dataset
for n in off.DATASETS:
    ch=[off.CPD[(n,m)] for m in off.CHEAP]; ex=[off.CPD[(n,m)] for m in off.EXPENSIVE]
    print(n,"exp/cheap ratio range",min(ex)/max(ch),max(ex)/min(ch))
json.dump(out,open("results/review_fixes2_2026-12-13.json","w"),indent=1,default=str)
print("wrote results/review_fixes2_2026-12-13.json")

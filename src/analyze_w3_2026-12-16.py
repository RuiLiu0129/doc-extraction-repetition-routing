#!/usr/bin/env python3
import glob, json, math, os, sys
from collections import Counter, defaultdict
BASE=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(BASE); sys.path.insert(0,"src")
from step1_multipage_smoke import norm
COMPETING={"contributions_and_grants_current_year":"8 Contributions and grants (Part VIII, line 1h) prior year","program_service_revenue_current_year":"9 Program service revenue (Part VIII, line 2g) prior year","total_revenue_current_year":"12 Total revenue (add lines 8 through 11) prior year","total_expenses_current_year":"18 Total expenses (add lines 13-17) prior year","total_assets_end_of_year":"20 Total assets (Part X, line 16) beginning of year","total_liabilities_end_of_year":"21 Total liabilities (Part X, line 26) beginning of year","net_assets_end_of_year":"22 Net assets or fund balances (Part X, line 32) beginning of year"}
all_docs=[json.loads(l) for l in open("data/form990/docs.jsonl")][:200]
gold_d={d["doc_id"]:dict(d["gold"]) for d in all_docs}
strat={}
for line in open("results/openrouter_qwen_qwen3-235b-a22b-2507_form990_fulltext_schema.jsonl"):
    r=json.loads(line); strat[(r["doc"],r["key"])]=r["stratum"]
comp={}
for d in all_docs:
    lines={}
    for line in d["text"].split("\n"):
        if ": " in line:
            k,v=line.split(": ",1); lines.setdefault(k,v)
    for f,lab in COMPETING.items():
        if lab in lines: comp[(d["doc_id"],f)]=lines[lab]
def load_rows(patterns):
    rows={}; dup=0
    for pat in patterns:
        for fn in sorted(glob.glob(pat)):
            for l in open(fn):
                if not l.strip(): continue
                r=json.loads(l); k=(r["doc"],r.get("key",""))
                if k in rows: dup+=1; continue
                rows[k]=r
    return list(rows.values()),dup
def f990(patterns):
    rows,dup=load_rows(patterns)
    rows=[r for r in rows if r["doc"] in gold_d and r.get("key")]
    by=defaultdict(lambda:[0,0]); picks=elig=0
    for r in rows:
        s=strat.get((r["doc"],r["key"]),r.get("stratum")); by[s][1]+=1; by["all"][1]+=1
        if r.get("correct", norm(r["pred"])==norm(gold_d[r["doc"]].get(r["key"],""))): by[s][0]+=1; by["all"][0]+=1
        cv=comp.get((r["doc"],r["key"])); gv=gold_d[r["doc"]].get(r["key"])
        if cv is not None and gv is not None and norm(cv)!=norm(gv):
            elig+=1; picks+=norm(r["pred"])==norm(cv)
    gold_n=Counter(strat.values()); gold_n["all"]=sum(gold_n.values()); out={}
    for s in ["all","repeated-conflicting","single","repeated-identical"]:
        tp,att=by[s]; g=gold_n[s]; p=tp/att if att else 0; rc=tp/g if g else 0
        out[s]={"tp":tp,"attempted":att,"gold":g,"f1":round(2*p*rc/(p+rc),4) if p+rc else 0}
    out.update(prior_picks=picks,prior_eligible=elig,prior_pick_rate=round(picks/elig,4) if elig else None,docs_seen=len({r["doc"] for r in rows}),dup_rows=dup)
    return out
form={}
for m in ["sonnet","gpt5","geminipro"]:
    form[m]={"swapped":f990([f"results/form990_swapped_{m}_2026-12-16*.jsonl"]),
             "unlabelled":f990([f"results/dec16_form990_unlabelled_{m}*.jsonl"])}
    for c,s in form[m].items():
        print(m,c,"confF1",s["repeated-conflicting"]["f1"],f"{s['repeated-conflicting']['tp']}/{s['repeated-conflicting']['gold']}","allF1",s["all"]["f1"],"prior",s["prior_picks"],"/",s["prior_eligible"],s["prior_pick_rate"],"docs",s["docs_seen"],"dup",s["dup_rows"])
PREFIX={"sonnet":"openrouter_anthropic_claude-sonnet-4.5","gpt5":"openrouter_openai_gpt-5","geminipro":"openrouter_google_gemini-3.1-pro-preview"}
man=json.load(open("results/probe_schema_fulltext_manifest.json"))
def tmap(patterns,arm=None):
    rows,_=load_rows(patterns); out={}
    for r in rows:
        doc=r["doc"]
        if arm: doc=doc.replace(f"cuad-probe-{arm}-","")
        k=(doc,r["key"]); prev=out.get(k)
        if prev is None or (r["correct"] and not prev[0]): out[k]=(bool(r["correct"]),r["pred"])
    return out
def mcnemar(b,c):
    n=b+c
    return 1.0 if n==0 else min(1.0,2*sum(math.comb(n,i) for i in range(min(b,c)+1))/2**n)
probe={}
for short,p in PREFIX.items():
    maps={"control":tmap([f"results/{p}_test102_fulltext_schema.jsonl"]),
          "restated":tmap([f"results/{p}_probe_conflicting_schema_fulltext.jsonl"],"conflicting"),
          "neutral":tmap([f"results/{p}_probe_neutral_schema_fulltext*.jsonl"],"neutral")}
    e={}; per={}
    for arm,mp in maps.items():
        ok=picks=missed=0; per[arm]=[]
        for m in man:
            got=mp.get((m["source_doc"],m["field"]))
            if got is None: missed+=1; per[arm].append(False); continue
            per[arm].append(got[0]); ok+=got[0]
            if arm!="control" and not got[0] and norm(got[1])==norm(m["injected_value"]): picks+=1
        e[arm]={"correct":ok,"n":len(man),"injected_picks":picks,"missed":missed}
    for a,b in [("control","neutral"),("restated","neutral"),("control","restated")]:
        bb=sum(1 for x,y in zip(per[a],per[b]) if x and not y); cc=sum(1 for x,y in zip(per[a],per[b]) if y and not x)
        e[f"mcnemar_{a}_vs_{b}"]={"b":bb,"c":cc,"p":round(mcnemar(bb,cc),4)}
    probe[short]=e; print(short,json.dumps(e))
# The API spend log (logs/) is not shipped; when it is absent, keep the spend
# already recorded in the stored results file instead of failing.
if os.path.exists("logs/w3_spend.txt"):
    spend=float(open("logs/w3_spend.txt").read())
elif os.path.exists("results/w3_expensive_2026-12-16.json"):
    spend=json.load(open("results/w3_expensive_2026-12-16.json")).get("spend_file")
else:
    spend=None
out={"form990_expensive_swapped":form,"probe_expensive_neutral":probe,"spend_file":spend}
json.dump(out,open("results/w3_expensive_2026-12-16.json","w"),indent=1)
print("spend_file",out["spend_file"])

#!/usr/bin/env python3
import json, math, os, sys
from collections import Counter, defaultdict
BASE=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(BASE); sys.path.insert(0,"src")
from step1_multipage_smoke import norm
# Form990 scoring copied from analyze_listspans_form990_2026-12-15.py
COMPETING={"contributions_and_grants_current_year":"8 Contributions and grants (Part VIII, line 1h) prior year","program_service_revenue_current_year":"9 Program service revenue (Part VIII, line 2g) prior year","total_revenue_current_year":"12 Total revenue (add lines 8 through 11) prior year","total_expenses_current_year":"18 Total expenses (add lines 13-17) prior year","total_assets_end_of_year":"20 Total assets (Part X, line 16) beginning of year","total_liabilities_end_of_year":"21 Total liabilities (Part X, line 26) beginning of year","net_assets_end_of_year":"22 Net assets or fund balances (Part X, line 32) beginning of year"}
LABELLED={"qwen":"results/openrouter_qwen_qwen3-235b-a22b-2507_form990_fulltext_schema.jsonl","mini":"results/openrouter_openai_gpt-5-mini_form990_fulltext_schema.jsonl","flash":"results/openrouter_google_gemini-3-flash-preview_form990_fulltext_schema.jsonl","haiku":"results/openrouter_anthropic_claude-haiku-4.5_form990_fulltext_schema.jsonl"}
all_docs=[json.loads(l) for l in open("data/form990/docs.jsonl")]
def f990(path,n=200):
    docs=all_docs[:n]; docset={d["doc_id"] for d in docs}; gold_d={d["doc_id"]:dict(d["gold"]) for d in docs}
    strat={}
    for line in open(LABELLED["qwen"]):
        r=json.loads(line)
        if r["doc"] in docset: strat[(r["doc"],r["key"])]=r["stratum"]
    comp={}
    for d in docs:
        lines={}
        for line in d["text"].split("\n"):
            if ": " in line:
                k,v=line.split(": ",1); lines.setdefault(k,v)
        for f,lab in COMPETING.items():
            if lab in lines: comp[(d["doc_id"],f)]=lines[lab]
    rows=[r for r in (json.loads(l) for l in open(path) if l.strip()) if r["doc"] in docset and r.get("key")]
    by=defaultdict(lambda:[0,0]); picks=elig=0
    for r in rows:
        s=strat.get((r["doc"],r["key"]),r.get("stratum")); by[s][1]+=1; by["all"][1]+=1
        if r["correct"]: by[s][0]+=1; by["all"][0]+=1
        cv=comp.get((r["doc"],r["key"])); gv=gold_d[r["doc"]].get(r["key"])
        if cv is not None and gv is not None and norm(cv)!=norm(gv):
            elig+=1; picks+=norm(r["pred"])==norm(cv)
    gold_n=Counter(strat.values()); gold_n["all"]=sum(gold_n.values()); out={}
    for s in ["all","repeated-conflicting","single","repeated-identical"]:
        tp,att=by[s]; g=gold_n[s]; p=tp/att if att else 0; rc=tp/g if g else 0
        out[s]={"tp":tp,"attempted":att,"gold":g,"f1":round(2*p*rc/(p+rc),4) if p+rc else 0}
    out.update(prior_picks=picks,prior_eligible=elig,prior_pick_rate=round(picks/elig,4) if elig else None,
               docs_seen=len({r["doc"] for r in rows}))
    return out
form={}
for m in LABELLED:
    form[m]={"unlabelled_200":f990(f"results/form990_unlabelled_{m}_2026-12-15.jsonl"),
             "swapped_200":f990(f"results/form990_swapped_{m}_2026-12-15.jsonl")}
    for c,s in form[m].items():
        print(m,c,"confF1",s["repeated-conflicting"]["f1"],f"{s['repeated-conflicting']['tp']}/{s['repeated-conflicting']['gold']}",
              "prior",s["prior_picks"],"/",s["prior_eligible"],s["prior_pick_rate"],"docs",s["docs_seen"])
# Probe neutral vs restated (conflicting) vs control, cheap-4
PREFIX={"qwen":"openrouter_qwen_qwen3-235b-a22b-2507","mini":"openrouter_openai_gpt-5-mini",
"flash":"openrouter_google_gemini-3-flash-preview","haiku":"openrouter_anthropic_claude-haiku-4.5"}
man=json.load(open("results/probe_schema_fulltext_manifest.json"))
def tmap(path,arm=None):
    out={}
    for l in open(path):
        r=json.loads(l); doc=r["doc"]
        if arm: doc=doc.replace(f"cuad-probe-{arm}-","")
        k=(doc,r["key"]); prev=out.get(k)
        if prev is None or (r["correct"] and not prev[0]): out[k]=(bool(r["correct"]),r["pred"])
    return out
def mcnemar(b,c):
    n=b+c
    return 1.0 if n==0 else min(1.0,2*sum(math.comb(n,i) for i in range(min(b,c)+1))/2**n)
probe={}
for short,p in PREFIX.items():
    maps={"control":tmap(f"results/{p}_test102_fulltext_schema.jsonl"),
          "restated":tmap(f"results/{p}_probe_conflicting_schema_fulltext.jsonl","conflicting"),
          "neutral":tmap(f"results/{p}_probe_neutral_schema_fulltext.jsonl","neutral")}
    e={}
    for subset,items in [("all50",man),("agreement41",[m for m in man if m["field"]=="Agreement Date"])]:
        e[subset]={}
        per={}
        for arm,mp in maps.items():
            ok=picks=missed=0; per[arm]=[]
            for m in items:
                got=mp.get((m["source_doc"],m["field"]))
                if got is None: missed+=1; per[arm].append(False); continue
                per[arm].append(got[0]); ok+=got[0]
                if arm!="control" and not got[0] and norm(got[1])==norm(m["injected_value"]): picks+=1
            e[subset][arm]={"correct":ok,"n":len(items),"injected_picks":picks,"missed":missed}
        for a,b in [("control","neutral"),("restated","neutral")]:
            bb=sum(1 for x,y in zip(per[a],per[b]) if x and not y)
            cc=sum(1 for x,y in zip(per[a],per[b]) if y and not x)
            e[subset][f"mcnemar_{a}_vs_{b}"]={"b":bb,"c":cc,"p":round(mcnemar(bb,cc),4)}
    probe[short]=e; print(short,json.dumps(e))
out={"form990_paired_200":form,"probe_neutral":probe,
     "spend_file_total":float(open("logs/dec16_remaining_spend.txt").read())}
json.dump(out,open("results/dec16_remaining_analyses.json","w"),indent=1,ensure_ascii=False)
print("wrote results/dec16_remaining_analyses.json spend",out["spend_file_total"])

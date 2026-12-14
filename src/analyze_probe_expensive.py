import json, os, sys
from math import comb
sys.path.insert(0,"src")
from step1_multipage_smoke import norm

man=json.load(open("results/probe_injected_conflict_manifest.json"))
MODELS={
 "sonnet":("openrouter_anthropic_claude-sonnet-4.5","results/openrouter_anthropic_claude-sonnet-4.5_test102.jsonl"),
 "gpt5":("openrouter_openai_gpt-5","results/openrouter_openai_gpt-5_test102.jsonl"),
 "gempro":("openrouter_google_gemini-3.1-pro-preview","results/openrouter_google_gemini-3.1-pro-preview_probe_control.jsonl"),
}
def load(p):
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else None
def outcome(rows, doc_id, m):
    rs=[r for r in rows if r["doc"]==doc_id and r["key"]==m["field"]]
    if not rs: return "missed"
    if any(r["correct"] for r in rs): return "correct"
    if any(norm(r["pred"])==norm(m["injected_value"]) for r in rs): return "picked"
    return "wrong"
def mcnemar(a,b):  # paired correct booleans
    n01=sum(1 for x,y in zip(a,b) if x and not y)
    n10=sum(1 for x,y in zip(a,b) if y and not x)
    n=n01+n10
    if n==0: return n01,n10,1.0
    k=min(n01,n10)
    p=2*sum(comb(n,i) for i in range(k+1))/2**n
    return n01,n10,min(p,1.0)
for name,(prefix,ctrl_path) in MODELS.items():
    ctrl=load(ctrl_path)
    res={}
    if ctrl:
        res["control"]=[outcome(ctrl,m["source_doc"],m)=="correct" for m in man]
    for arm in ("identical","conflicting"):
        rows=load(f"results/{prefix}_probe_{arm}.jsonl")
        if rows is None: print(name,arm,"MISSING"); continue
        outs=[outcome(rows,f"probe-{arm}-{m['source_doc']}",m) for m in man]
        res[arm]=[o=="correct" for o in outs]
        res[arm+"_picked"]=sum(1 for o in outs if o=="picked")
        res[arm+"_missed"]=sum(1 for o in outs if o=="missed")
    line=f"{name}: "
    for k in ("control","identical","conflicting"):
        if k in res: line+=f"{k} {sum(res[k])}/50  "
    if "conflicting_picked" in res: line+=f"picked {res['conflicting_picked']}/50 missed_conf {res['conflicting_missed']} missed_ident {res.get('identical_missed')}"
    print(line)
    if "control" in res:
        for arm in ("identical","conflicting"):
            if arm in res:
                n01,n10,p=mcnemar(res["control"],res[arm])
                print(f"  McNemar control vs {arm}: ctrl-only {n01}, arm-only {n10}, p={p:.4g}")

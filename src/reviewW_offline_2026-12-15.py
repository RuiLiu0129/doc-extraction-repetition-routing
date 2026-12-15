#!/usr/bin/env python3
"""Harsh-review W1/W2/W4 offline verification (2026-12-15). $0, no API.
Set-valued gold, first-span order, 55-field audit, label x group,
boundary-tolerant scoring, Governing Law diffs, numeric claims.
Writes results/reviewW_offline_2026-12-15.json (new file)."""
import importlib.util, json, os, re, statistics, sys, unicodedata
from collections import Counter, defaultdict
os.environ.setdefault("HF_HUB_OFFLINE","1"); os.environ.setdefault("HF_DATASETS_OFFLINE","1")
BASE=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0,os.path.join(BASE,"src")); os.chdir(BASE)
spec=importlib.util.spec_from_file_location("off",os.path.join(BASE,"src","offline_analyses_schema_2026-12-13.py"))
off=importlib.util.module_from_spec(spec); spec.loader.exec_module(off)
from step1_multipage_smoke import norm, CUAD_SHORT_LABELS, load_cuad

cuad=off.DS("cuad")
docs={d["doc_id"]:d for d in load_cuad(102,split="test")}
raw=json.load(open("data/test.json"))
all_ans={}; ans_start={}; npara=[]
for i,entry in enumerate(raw["data"][:102]):
    npara.append(len(entry["paragraphs"]))
    for para in entry["paragraphs"]:
        for qa in para["qas"]:
            m=re.search(r'related to "([^"]+)"',qa["question"])
            if not m or m.group(1) not in CUAD_SHORT_LABELS: continue
            k=(f"cuad-test-{i}",m.group(1))
            for a in qa.get("answers") or []:
                if a.get("text"):
                    all_ans.setdefault(k,[]).append(a["text"])
                    ans_start.setdefault(k,[]).append(a.get("answer_start"))

_tokcache={}
def toks(s):
    if s not in _tokcache: _tokcache[s]=re.findall(r"[a-z0-9]+",str(s).lower())
    return _tokcache[s]
def tokset(s): return set(toks(s))
def jac(a,b):
    A,B=tokset(a),tokset(b); return len(A&B)/len(A|B) if A and B else 0.0
def token_f1(a,b):
    A,B=Counter(toks(a)),Counter(toks(b))
    if not A or not B: return 0.0
    inter=sum((A&B).values()); p=inter/sum(A.values()); r=inter/sum(B.values())
    return 2*p*r/(p+r) if p+r else 0.0
def f1(tp,att,gold): return off.f1(tp,att,gold)[2]

def norm2(s):
    """NFKC + punctuation/quote/section-number tolerant."""
    t=unicodedata.normalize("NFKC",str(s)).lower()
    t=t.replace("’","'").replace("‘","'").replace("“",'"').replace("”",'"')
    t=re.sub(r"^\s*(section|article|clause|§)?\s*\d+(\.\d+)*[.):\-]?\s+","",t)  # leading sec no
    t=re.sub(r"[^a-z0-9]+"," ",t)
    return re.sub(r"\s+"," ",t).strip()

_snapcache={}
def snap(pred,doc):
    """Closest document substring: find pred's token sequence approx by
    locating first/last 4-token anchors; return candidate span text or None.
    Cheap approach: if norm2(pred) in norm2(doc) -> exact substring hit.
    Else slide over doc sentences/clauses split on . ; and newlines."""
    text=docs[doc]["text"]
    if doc not in _snapcache: _snapcache[doc]=norm2(text)
    if norm2(pred) and norm2(pred) in _snapcache[doc]: return pred
    return None  # snap = verbatim substring after norm2 only

conf=[k for k,s in cuad.gold_stratum.items() if s=="repeated-conflicting"]
nonp=[k for k in conf if k[1]!="Parties"]
clean=sorted(k for k in nonp if k[1]!="Effective Date")
out={"meta":{"date":"2026-12-15","api_calls":0,"n_conf":len(conf),"n_nonp":len(nonp),"n_clean":len(clean)}}
print(out["meta"], Counter(k[1] for k in nonp))

# ---- W1a first-span order
order={"fields_multi":0,"first_is_earliest":0,"first_not_earliest":0,"ties":0}
nonp_order=Counter()
for k,starts in ans_start.items():
    if len(starts)<2: continue
    order["fields_multi"]+=1
    tag="first_is_earliest" if starts[0]==min(starts) else "first_not_earliest"
    order[tag]+=1
    if k in nonp: nonp_order[tag]+=1; nonp_order["n"]+=1
    if len(set(starts))<len(starts): order["ties"]+=1
out["first_span_order"]={**order,"nonparties_conf":dict(nonp_order),"paragraphs_per_doc":Counter(npara)}
print("first-span order",out["first_span_order"])

# ---- generic subset scorer
def score_subset(subset,snap_models=False):
    res={}
    for m in off.MODELS:
        att=tp_first=tp_set=tp_norm2=tp_snap=tp_ov=0
        tf1_sum=0.0; gold_in=pred_in=0
        for k in subset:
            r=cuad.pred[m].get(k)
            if r is None or not str(r.get("pred","")).strip(): continue
            att+=1; p=r["pred"]; gold=cuad.gold_val[k]; cands=all_ans.get(k,[gold])
            tp_first+=norm(p)==norm(gold)
            tp_set+=any(norm(p)==norm(c) for c in cands)
            tp_norm2+=any(norm2(p)==norm2(c) for c in cands)
            tp_ov+=any(jac(p,c)>=0.5 for c in cands)
            tf1_sum+=max(token_f1(p,c) for c in cands)
            np_,ng=norm2(p),norm2(gold)
            gold_in+=bool(ng) and ng in np_
            pred_in+=bool(np_) and np_ in ng
            if snap_models:
                s=snap(p,k[0])
                tp_snap+=bool(s) and any(norm2(s)==norm2(c) for c in cands)
        g=len(subset)
        res[m]={"att":att,"gold":g,
          "exact_first_tp":tp_first,"exact_first_f1":round(f1(tp_first,att,g),4),
          "exact_set_tp":tp_set,"exact_set_f1":round(f1(tp_set,att,g),4),
          "exact_norm2_set_tp":tp_norm2,"exact_norm2_set_f1":round(f1(tp_norm2,att,g),4),
          "overlap_tp":tp_ov,"overlap_f1":round(f1(tp_ov,att,g),4),
          "mean_best_token_f1_attempted":round(tf1_sum/att,4) if att else 0,
          "mean_best_token_f1_per_gold":round(tf1_sum/g,4) if g else 0,
          "gold_inside_pred":gold_in,"pred_inside_gold":pred_in}
        if snap_models: res[m].update({"snap_tp":tp_snap,"snap_f1":round(f1(tp_snap,att,g),4)})
    return res

for name,subset in [("conf_all",conf),("conf_excl_parties",nonp),("clean41",clean)]:
    out[name]=score_subset(subset,snap_models=(name!="conf_all"))
    print(name,{m:(v["att"],v["exact_first_f1"],v["exact_set_f1"],v["exact_norm2_set_f1"],v["overlap_f1"]) for m,v in out[name].items()})

# attempts framing check: verbatim any-candidate hits among attempts
out["verbatim_attempts"]={m:{"att_nonp":out["conf_excl_parties"][m]["att"],
  "set_tp_nonp":out["conf_excl_parties"][m]["exact_set_tp"],
  "first_tp_nonp":out["conf_excl_parties"][m]["exact_first_tp"],
  "att_all":out["conf_all"][m]["att"],"set_tp_all":out["conf_all"][m]["exact_set_tp"]} for m in off.MODELS}
print(out["verbatim_attempts"])

# ---- W1b audit 55: classify competing spans
# Heuristic + manual-inspectable dump: distinct norm values; alias if norm2 equal
# or token jaccard>=0.8 or one contains other; else distinct-content.
# For clause labels distinct clauses = equally-valid candidates (CUAD multi-span);
# for date/law labels distinct values = true conflict candidates.
CLAUSE={"Minimum Commitment","Termination For Convenience","Notice Period To Terminate Renewal","Expiration Date"}
audit=[]
for k in sorted(nonp):
    vals=all_ans.get(k,[]); distinct=[]
    seen=set()
    for v in vals:
        if norm(v) not in seen: seen.add(norm(v)); distinct.append(v)
    # alias collapse
    groups=[]
    for v in distinct:
        placed=False
        for g in groups:
            if norm2(v)==norm2(g[0]) or jac(v,g[0])>=0.8 or norm2(v) in norm2(g[0]) or norm2(g[0]) in norm2(v):
                g.append(v); placed=True; break
        if not placed: groups.append([v])
    if len(groups)<=1: cls="alias/format variants only"
    elif k[1] in CLAUSE: cls="multiple distinct clauses (equally-valid multi-span candidates)"
    else: cls="distinct values (true-conflict candidates)"
    audit.append({"doc":k[0],"label":k[1],"n_annot":len(vals),"n_distinct_norm":len(distinct),
                  "n_groups":len(groups),"class":cls,
                  "gold_first":cuad.gold_val[k][:160],
                  "others":[v[:160] for v in distinct[1:4]]})
out["audit55"]={"by_class":dict(Counter(a["class"] for a in audit)),
  "by_label_class":{f"{lab}|{cls}":n for (lab,cls),n in Counter((a["label"],a["class"]) for a in audit).items()},
  "fields":audit}
print(out["audit55"]["by_class"]); print(out["audit55"]["by_label_class"])

# ---- W2 label x group
labels=["Governing Law","Minimum Commitment","Termination For Convenience","Expiration Date",
        "Effective Date","Notice Period To Terminate Renewal","Document Name","Agreement Date","Parties"]
lg={}
for lab in labels:
    for grp in ("single","repeated-identical","repeated-conflicting"):
        subset=[k for k,s in cuad.gold_stratum.items() if k[1]==lab and s==grp]
        if not subset: continue
        sc=score_subset(subset)
        lg[f"{lab}|{grp}"]={"n":len(subset),
          "gold_char_median":statistics.median([len(str(cuad.gold_val[k])) for k in subset]),
          "models":{m:{kk:v[kk] for kk in ("att","exact_first_f1","exact_set_f1","exact_norm2_set_f1","overlap_f1","mean_best_token_f1_per_gold")} for m,v in sc.items()}}
        print(lab,grp,len(subset),{m:(v["exact_first_f1"],v["exact_set_f1"],v["overlap_f1"]) for m,v in sc.items()})
out["label_x_group"]=lg

# strata overall + gold length confound
for grp in ("single","repeated-identical","repeated-conflicting"):
    subset=[k for k,s in cuad.gold_stratum.items() if s==grp]
    out[f"stratum_{grp}"]={"n":len(subset),"labels":dict(Counter(k[1] for k in subset)),
      "gold_char_median":statistics.median([len(str(cuad.gold_val[k])) for k in subset]),
      "models":score_subset(subset) if grp!="repeated-conflicting" else "see conf_all"}
    print(grp,len(subset),out[f"stratum_{grp}"]["labels"],"medchars",out[f"stratum_{grp}"]["gold_char_median"])

# ---- Governing Law diffs (conflicting + all exact-fail/overlap-pass)
gl=[]
for k in sorted([k for k in nonp if k[1]=="Governing Law"]):
    for m in off.MODELS:
        r=cuad.pred[m].get(k)
        if r: gl.append({"doc":k[0],"model":m,"gold":cuad.gold_val[k],
                         "cands":all_ans.get(k,[]),"pred":r["pred"],
                         "exact_first":norm(r["pred"])==norm(cuad.gold_val[k]),
                         "exact_set":any(norm(r["pred"])==norm(c) for c in all_ans.get(k,[])),
                         "norm2_set":any(norm2(r["pred"])==norm2(c) for c in all_ans.get(k,[])),
                         "jac_gold":round(jac(r["pred"],cuad.gold_val[k]),3)})
out["governing_law_conf_examples"]=gl
print("GL conf examples",len(gl),"exact_set",sum(x["exact_set"] for x in gl),"norm2",sum(x["norm2_set"] for x in gl))
for x in gl[:14]: print(x["doc"],x["model"],"GOLD:",x["gold"][:110],"|| PRED:",x["pred"][:110],"jac",x["jac_gold"])

# ---- W4 numeric
# STP recompute excl Parties: doc fully correct on attempted? Use gold fields:
# all gold fields exact-first correct (missing=wrong), with/without Parties.
stp={}
for m in off.MODELS:
    for excl in (False,True):
        ok=0
        for doc in docs:
            ks=[k for k in cuad.gold_val if k[0]==doc and not (excl and k[1]=="Parties")]
            if ks and all(cuad.pred[m].get(k) and norm(cuad.pred[m][k]["pred"])==norm(cuad.gold_val[k]) for k in ks): ok+=1
        stp.setdefault(m,{})["excl_parties" if excl else "all"]=ok
out["stp_cuad"]=stp; print("STP",stp)
# Parties conflicting docs
out["parties_conf_docs"]=len({k[0] for k in conf if k[1]=="Parties"})
# overlap ranking overall CUAD (any-annotated jac>=0.5)
allk=list(cuad.gold_val.keys())
out["cuad_overall"]=score_subset(allk)
print("cuad overall overlap rank",sorted(((m,v["overlap_f1"],v["exact_first_f1"]) for m,v in out["cuad_overall"].items()),key=lambda x:-x[1]))
# Flash rank exact
print("cuad exact rank",sorted(((m,v["exact_first_f1"]) for m,v in out["cuad_overall"].items()),key=lambda x:-x[1]))
# rule baseline excl Parties: first-in-doc / random / most-frequent over candidates
# candidate = distinct annotated spans; correct if chosen == first-annotated gold (paper def)
import random
rng=random.Random(0); rule={}; _ntcache={}
for name,subset in [("conf_all",conf),("conf_excl_parties",nonp),("clean41",clean)]:
    res={}
    for strat in ("first_in_doc","earliest_start","random","most_frequent_text"):
        tps=[]
        for trial in range(200 if strat=="random" else 1):
            tp=0
            for k in subset:
                vals=all_ans.get(k,[]); starts=ans_start.get(k,[])
                distinct=[]; seen=set()
                for v,s in zip(vals,starts):
                    if norm(v) not in seen: seen.add(norm(v)); distinct.append((v,s))
                nt=_ntcache.setdefault(k[0],norm(docs[k[0]]["text"]))
                def pos(v):
                    q=nt.find(norm(v)); return q if q>=0 else len(nt)+1
                if strat=="earliest_start": pick=min(distinct,key=lambda x:x[1])[0]
                elif strat=="first_in_doc": pick=min(distinct,key=lambda x:pos(x[0]))[0]
                elif strat=="random": pick=rng.choice(distinct)[0]
                else: pick=max(distinct,key=lambda x:(nt.count(norm(x[0])),-pos(x[0])))[0]
                tp+=norm(pick)==norm(cuad.gold_val[k])
            tps.append(tp)
        tp=statistics.mean(tps); res[strat]={"tp_mean":tp,"f1":round(f1(tp,len(subset),len(subset)),4)}
    rule[name]=res; print("rule",name,res)
out["rule_baseline"]=rule
# mini Governing Law contribution
gl_all=[k for k in cuad.gold_val if k[1]=="Governing Law"]
out["mini_governing"]={"n_gl":len(gl_all),
  "mini_exact_tp":sum(1 for k in gl_all if cuad.pred["mini"].get(k) and norm(cuad.pred["mini"][k]["pred"])==norm(cuad.gold_val[k])),
  "qwen_exact_tp":sum(1 for k in gl_all if cuad.pred["qwen"].get(k) and norm(cuad.pred["qwen"][k]["pred"])==norm(cuad.gold_val[k]))}
print(out["mini_governing"])
# 41 vs 44 subsets
clause44=[k for k in nonp if len(str(cuad.gold_val[k]).split())>8]
out["subsets"]={"clean41":len(clean),"clause44_gt8tok_nonp":len(clause44),
  "clause44_labels":dict(Counter(k[1] for k in clause44)),
  "clean_short":[k[1] for k in clean if len(str(cuad.gold_val[k]).split())<=8],
  "eff_clause_in44":sum(1 for k in clause44 if k[1]=="Effective Date")}
print(out["subsets"])
# selection tie count from review4
r4=json.load(open("results/review4_analyses_2026-12-14.json"))
out["selection_review4_keys"]=list(r4.keys())
cs=r4.get("clause_selection",{})
out["selection_per_model"]=cs.get("models",{}) if cs else {}
out["selection_pooled"]=cs.get("pooled_jaccard_ge_0.5",{}) if cs else {}
print(out["selection_per_model"])

# length-bin x stratum (confound check), exact-set F1 pooled models separately
bins=[(0,30),(31,100),(101,250),(251,10**9)]
lb={}
for grp in ("single","repeated-identical","repeated-conflicting"):
    for lo,hi in bins:
        subset=[k for k,s in cuad.gold_stratum.items() if s==grp and lo<=len(str(cuad.gold_val[k]))<=hi]
        if subset: lb[f"{grp}|{lo}-{hi}"]={"n":len(subset),"labels":dict(Counter(k[1] for k in subset)),
            "models":{m:v["exact_set_f1"] for m,v in score_subset(subset).items()}}
out["length_bin_x_stratum_exact_set"]=lb
for k,v in lb.items(): print("lenbin",k,v["n"],v["models"])
# same-label pooled: 5 clean labels single vs conflicting
for labset_name,labs in [("clean5",["Governing Law","Minimum Commitment","Termination For Convenience","Expiration Date","Notice Period To Terminate Renewal"])]:
    for grp in ("single","repeated-conflicting"):
        subset=[k for k,s in cuad.gold_stratum.items() if k[1] in labs and s==grp]
        out[f"same_label_{labset_name}_{grp}"]={"n":len(subset),"models":score_subset(subset) if grp!="repeated-conflicting" else "see conf_all"}
        print("samelabel",grp,len(subset),{m:(v["exact_first_f1"],v["exact_set_f1"],v["overlap_f1"],v["mean_best_token_f1_per_gold"]) for m,v in score_subset(subset).items()})
json.dump(out,open("results/reviewW_offline_2026-12-15.json","w"),indent=1,default=str)
print("wrote results/reviewW_offline_2026-12-15.json")

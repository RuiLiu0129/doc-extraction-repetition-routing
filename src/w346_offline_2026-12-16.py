#!/usr/bin/env python3
"""W4/W6 offline ($0): CUAD cascade set-valued; strata Single(loc.); fig_cost."""
import importlib.util, json, os, random, statistics, sys
os.environ.setdefault("HF_HUB_OFFLINE","1"); os.environ.setdefault("HF_DATASETS_OFFLINE","1")
BASE=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0,os.path.join(BASE,"src")); os.chdir(BASE)
spec=importlib.util.spec_from_file_location("off",os.path.join(BASE,"src","offline_analyses_schema_2026-12-13.py"))
off=importlib.util.module_from_spec(spec); spec.loader.exec_module(off)
from step1_multipage_smoke import norm
data={n:off.DS(n) for n in off.DATASETS}; data["kleister"].add_alias_sonnet()
out={}
# CUAD all answers
cuad=data["cuad"]; allans={}
spec2=importlib.util.spec_from_file_location("ab",os.path.join(BASE,"src","run_legAB_2026-12-15.py"))
ab=importlib.util.module_from_spec(spec2); spec2.loader.exec_module(ab)
for d in ab.load_all()[:102]:
    for lab,vals in d.get("all_answers",{}).items(): allans[(d["doc_id"],lab)]=vals
def set_correct(k,r):
    p=str(r.get("pred",""))
    return bool(p.strip()) and any(norm(p)==norm(a) for a in allans.get(k,[cuad.gold_val.get(k,"")]))
# verify baselines first-span vs set
base={}
for m in off.MODELS:
    pred=cuad.pred[m]
    base[m]={"first":off.f1(sum(r["correct"] for r in pred.values()),len(pred),cuad.ngold)[2],
             "set":off.f1(sum(set_correct(k,r) for k,r in pred.items()),len(pred),cuad.ngold)[2],
             "att":len(pred)}
print("CUAD baselines",{m:(round(v['first'],3),round(v['set'],3)) for m,v in base.items()})
out["cuad_baselines"]=base
def cascade(cheap,T,docs=None):
    docs=docs or cuad.doc_ids; final={}; esc=0
    for d in docs:
        c=cuad.by_doc[cheap].get(d,{}); e=cuad.by_doc["sonnet"].get(d,{})
        mc=min((off.conf_of(r) for r in c.values()),default=None)
        if mc is None or mc<T:
            esc+=1; chosen=dict(c)
            for k,er in e.items():
                cr=c.get(k)
                if cr is None or off.conf_of(cr)<T: chosen[k]=er
        else: chosen=c
        for k,r in chosen.items(): final[(d,k)]=r
    gold=sum(cuad.gold_per_doc[d] for d in docs)
    return {"f1_first":off.f1(sum(r["correct"] for r in final.values()),len(final),gold)[2],
            "f1_set":off.f1(sum(set_correct(k,r) for k,r in final.items()),len(final),gold)[2],
            "esc":esc,"esc_rate":esc/len(docs),"att":len(final),
            "cost_per_doc":off.CPD[("cuad",cheap)]+esc/len(docs)*off.CPD[("cuad","sonnet")]},final
casc={}
for cheap in ("qwen","haiku"):
    for T in (80,85,90,95,98,100):
        r,_=cascade(cheap,T); casc[f"{cheap}->sonnet T{T}"]=r
        print(cheap,T,{k:round(v,4) if isinstance(v,float) else v for k,v in r.items()})
out["cascade_cuad"]=casc
# bootstrap CI cascade T95 qwen set minus sonnet set, per doc tp/att/gold
_,final=cascade("qwen",95)
per={}
for d in cuad.doc_ids:
    rows={k:r for k,r in final.items() if k[0]==d}; srows=cuad.by_doc["sonnet"].get(d,{})
    per[d]=(sum(set_correct(k,r) for k,r in rows.items()),len(rows),
            sum(set_correct((d,k),r) for k,r in srows.items()),len(srows),cuad.gold_per_doc[d])
rng=random.Random(20261216); diffs=[]
docs=cuad.doc_ids
for _ in range(10000):
    samp=[rng.choice(docs) for _ in docs]
    tp=sum(per[d][0] for d in samp); att=sum(per[d][1] for d in samp)
    tp2=sum(per[d][2] for d in samp); att2=sum(per[d][3] for d in samp); g=sum(per[d][4] for d in samp)
    diffs.append(off.f1(tp,att,g)[2]-off.f1(tp2,att2,g)[2])
diffs.sort(); out["qwen_cascade_minus_sonnet_set_ci"]=[diffs[250],diffs[9750]]
print("cascade-sonnet set diff CI",out["qwen_cascade_minus_sonnet_set_ci"])
# held-out qwen->sonnet set-valued, same protocol review5
rows=[]
for seed in range(20261214,20261234):
    calib=random.Random(seed).sample(docs,30); ev=[d for d in docs if d not in set(calib)]
    best=max(((T,cascade("qwen",T,calib)[0]["f1_set"]) for T in (80,85,90,95,98)),key=lambda x:x[1])
    r,_=cascade("qwen",best[0],ev)
    srows={k:v for k,v in cuad.pred["sonnet"].items() if k[0] in set(ev)}
    solo=off.f1(sum(set_correct(k,v) for k,v in srows.items()),len(srows),sum(cuad.gold_per_doc[d] for d in ev))[2]
    rows.append({"seed":seed,"T":best[0],"eval_f1_set":r["f1_set"],"sonnet_solo_set":solo,
                 "esc_rate":r["esc_rate"],"cost_frac":r["cost_per_doc"]/off.CPD[("cuad","sonnet")]})
agg={"T_counts":{str(t):sum(r["T"]==t for r in rows) for t in (80,85,90,95,98)},
 "eval_mean":statistics.mean(r["eval_f1_set"] for r in rows),
 "solo_mean":statistics.mean(r["sonnet_solo_set"] for r in rows),
 "cost_frac_mean":statistics.mean(r["cost_frac"] for r in rows),
 "cost_frac_sd":statistics.pstdev([r["cost_frac"] for r in rows]),
 "cost_frac_min":min(r["cost_frac"] for r in rows),"cost_frac_max":max(r["cost_frac"] for r in rows),
 "overshoot":sum(r["cost_frac"]>=1 for r in rows),"rows":rows}
out["heldout_qwen_sonnet_set"]=agg; print("heldout",{k:v for k,v in agg.items() if k!="rows"})
# W6 strata located single
loc={}
for ds_name in ("kleister","extractbench","cuad"):
    ds=data[ds_name]; located={}
    for d in ds.docs:
        nt=norm(d["text"])
        for k,v in d["gold"]:
            nv=norm(v); located[(d["doc_id"],k)]=bool(nv) and len(nv)>=2 and nt.count(nv)>0
    single=[k for k,s in ds.gold_stratum.items() if s=="single"]
    sl=[k for k in single if located.get(k)]; su=[k for k in single if not located.get(k)]
    models=list(off.MODELS)+(["sonnet_alias"] if ds_name=="kleister" else [])
    row={}
    for m in models:
        def f1on(sub):
            tp=att=0
            for k in sub:
                r=ds.pred[m].get(k)
                if r is None: continue
                att+=1; tp+=bool(r["correct"])
            return {"tp":tp,"att":att,"gold":len(sub),"f1":off.f1(tp,att,len(sub))[2] if sub else None}
        row[m]={"single":f1on(single),"single_loc":f1on(sl),"single_unloc":f1on(su)}
    loc[ds_name]={"n_single":len(single),"n_loc":len(sl),"n_unloc":len(su),"models":row}
    print(ds_name,len(single),len(sl),len(su),{m:tuple(round(row[m][k]['f1'],3) if row[m][k]['f1'] is not None else None for k in ('single','single_loc','single_unloc')) for m in models})
out["single_located"]=loc
json.dump(out,open("results/w346_offline_2026-12-16.json","w"),indent=1)
# fig_cost set-valued CUAD + exact other datasets
import matplotlib
matplotlib.use("Agg"); matplotlib.rcParams["pdf.fonttype"]=42
import matplotlib.pyplot as plt
labels={"mini":"Mini","qwen":"Qwen","flash":"Flash","haiku":"Haiku","sonnet":"Sonnet","gpt5":"GPT-5","gemini":"Gemini-Pro"}
exact={"cuad":{m:base[m]["set"] for m in off.MODELS},
 "kleister":{"mini":0.749,"qwen":0.736,"flash":0.782,"haiku":0.778,"sonnet":0.801,"gpt5":0.759,"gemini":0.780},
 "extractbench":{"mini":0.522,"qwen":0.528,"flash":0.621,"haiku":0.538,"sonnet":0.651,"gpt5":0.602,"gemini":0.634}}
fig,axes=plt.subplots(1,3,figsize=(7.2,2.4),sharey=False)
for ax,ds_name,title in zip(axes,("cuad","kleister","extractbench"),("CUAD (set-valued exact)","Kleister (exact$^\\dagger$)","ExtractBench (exact)")):
    for m in off.MODELS:
        ax.scatter(off.CPD[(ds_name,m)],exact[ds_name][m],s=28)
        ax.annotate(labels[m],(off.CPD[(ds_name,m)],exact[ds_name][m]),fontsize=6,xytext=(2,2),textcoords="offset points")
    ax.set_xscale("log"); ax.set_xlabel("Billed cost ($/doc, log)",fontsize=7); ax.set_title(title,fontsize=8); ax.tick_params(labelsize=7); ax.grid(alpha=.3)
axes[0].set_ylabel("Exact F1",fontsize=7)
fig.tight_layout()
for p in ("../../document-extraction-paper-repetition-routing/files/paper3-acl2027-draft/fig_cost.pdf","results/fig_cost_setvalued.pdf"):
    fig.savefig(p,bbox_inches="tight")
print("fig saved")

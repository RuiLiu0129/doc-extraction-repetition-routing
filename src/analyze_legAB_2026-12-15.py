#!/usr/bin/env python3
"""Analyze Leg A/B Dec 15. Exact=norm equality vs first gold; semantic via
score_two_tier.canon; overlap=token Jaccard>=0.5 vs any annotated answer.
F1 micro: tp attempts gold."""
import importlib.util, json, os, re, sys, random
from collections import Counter, defaultdict
BASE=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(BASE); sys.path.insert(0,os.path.join(BASE,"src"))
spec=importlib.util.spec_from_file_location("ab","src/run_legAB_2026-12-15.py"); ab=importlib.util.module_from_spec(spec); spec.loader.exec_module(ab)
from step1_multipage_smoke import norm, stratum, count_occurrences
from score_two_tier import canon
docs=ab.load_all(); gold={}; strat={}; allans={}
for d in docs:
 for lab,val in d["gold"]:
  k=(d["doc_id"],lab); gold[k]=val; allans[k]=d["all_answers"].get(lab,[val])
  strat[k]=stratum(count_occurrences(val,d["text"]),len({norm(v) for v in allans[k]}),len(allans[k]))
def toks(s): return set(re.findall(r"[a-z0-9]+",str(s).lower()))
def jac(a,b):
 A,B=toks(a),toks(b); return len(A&B)/len(A|B) if A and B else 0
def load(path):
 import glob
 rows={}
 for fn in sorted(glob.glob(path.replace(".jsonl","*.jsonl"))):
  for line in open(fn):
   if line.strip():
    r=json.loads(line); rows.setdefault((r["doc"],r["key"]),r)
 return rows
def score(pred, keys):
 att=te=ts=to=0
 for k in keys:
  r=pred.get(k)
  if r is None or not str(r.get("pred","")).strip(): continue
  att+=1; p=str(r["pred"])
  te+=norm(p)==norm(gold[k]); ts+=canon(p)==canon(gold[k])
  to+=any(jac(p,c)>=0.5 for c in allans[k])
 f=lambda tp: 2*tp/(att+len(keys)) if att+len(keys) else 0
 return {"n_gold":len(keys),"attempted":att,"exact_tp":te,"exact_f1":round(f(te),4),
         "semantic_tp":ts,"semantic_f1":round(f(ts),4),"overlap_tp":to,"overlap_f1":round(f(to),4)}
out={}
# Leg A subsets
allk=list(gold)
subsets={
 "all":allk,
 "single":[k for k in allk if strat[k]=="single"],
 "identical":[k for k in allk if strat[k]=="repeated-identical"],
 "conflicting_as_annotated":[k for k in allk if strat[k]=="repeated-conflicting"],
 "conflicting_clean_excl_parties_effdate":[k for k in allk if strat[k]=="repeated-conflicting" and k[1] not in ("Parties","Effective Date")],
 "conflicting_excl_parties":[k for k in allk if strat[k]=="repeated-conflicting" and k[1]!="Parties"],
 "effective_date_all":[k for k in allk if k[1]=="Effective Date"],
 "effective_date_conflicting":[k for k in allk if k[1]=="Effective Date" and strat[k]=="repeated-conflicting"],
 "parties_conflicting":[k for k in allk if k[1]=="Parties" and strat[k]=="repeated-conflicting"],
}
# same-label single vs conflicting for clean labels
clean_labels=sorted({k[1] for k in subsets["conflicting_clean_excl_parties_effdate"]})
subsets["single_same_clean_labels"]=[k for k in allk if strat[k]=="single" and k[1] in clean_labels]
out["subset_sizes"]={k:len(v) for k,v in subsets.items()}
out["legA"]={}
for m in ["qwen","mini","flash","haiku"]:
 pred=load(f"results/legA_fulllabel_{m}.jsonl")
 out["legA"][m]={name:score(pred,keys) for name,keys in subsets.items()}
 # per-label clean conflicting
 per={}
 for lab in clean_labels:
  keys=[k for k in subsets["conflicting_clean_excl_parties_effdate"] if k[1]==lab]
  per[lab]=score(pred,keys)
 out["legA"][m]["per_label_clean_conflicting"]=per
 out["legA"][m]["docs_covered"]=len({k[0] for k in pred})
# bootstrap CI clean conflicting exact/overlap per model (doc resample)
rng=random.Random(20261215)
keys=subsets["conflicting_clean_excl_parties_effdate"]; bydoc=defaultdict(list)
for k in keys: bydoc[k[0]].append(k)
doclist=sorted(bydoc)
for m in out["legA"]:
 pred=load(f"results/legA_fulllabel_{m}.jsonl"); per={}
 for d in doclist:
  att=te=to=0
  for k in bydoc[d]:
   r=pred.get(k)
   if r is None or not str(r.get("pred","")).strip(): continue
   att+=1; te+=norm(r["pred"])==norm(gold[k]); to+=any(jac(r["pred"],c)>=0.5 for c in allans[k])
  per[d]=(te,to,att,len(bydoc[d]))
 be=[];bo=[]
 for _ in range(10000):
  s=[doclist[rng.randrange(len(doclist))] for _ in doclist]
  te=sum(per[d][0] for d in s);to=sum(per[d][1] for d in s);att=sum(per[d][2] for d in s);g=sum(per[d][3] for d in s)
  be.append(2*te/(att+g));bo.append(2*to/(att+g))
 ci=lambda xs:[round(sorted(xs)[250],4),round(sorted(xs)[9750],4)]
 out["legA"][m]["clean_conflicting_ci95"]={"exact":ci(be),"overlap":ci(bo)}
# Leg B clean 41
bkeys=[k for k in allk if strat[k]=="repeated-conflicting" and k[1] in
 ("Notice Period To Terminate Renewal","Expiration Date","Minimum Commitment","Governing Law","Termination For Convenience")]
out["legB"]={"n_gold":len(bkeys),"models":{}}
for m in ["qwen","mini","flash","haiku","sonnet"]:
 pred=load(f"results/legB_enumselect_{m}.jsonl")
 s=score(pred,bkeys)
 # candidate recall: gold exact/overlap among enumerated candidates
 ce=co=0
 for k in bkeys:
  cands=(pred.get(k) or {}).get("candidates",[])
  ce+=any(norm(c)==norm(gold[k]) for c in cands)
  co+=any(jac(c,gold[k])>=0.5 for c in cands)
 s.update({"docs_covered":len({k[0] for k in pred}),"candidate_exact_gold":ce,"candidate_overlap_gold":co,
           "mean_candidates":round(sum(len((pred.get(k) or {}).get("candidates",[])) for k in bkeys)/len(bkeys),2)})
 out["legB"]["models"][m]=s
json.dump(out,open("results/legAB_analyses_2026-12-15.json","w"),indent=1)
print(json.dumps(out["subset_sizes"],indent=1))
for m,v in out["legA"].items():
 print(m,"docs",v["docs_covered"],
  "cleanConf exact",v["conflicting_clean_excl_parties_effdate"]["exact_f1"],v["clean_conflicting_ci95"]["exact"],
  "overlap",v["conflicting_clean_excl_parties_effdate"]["overlap_f1"],
  "singleSameLab exact",v["single_same_clean_labels"]["exact_f1"],
  "all exact",v["all"]["exact_f1"],"effDate exact",v["effective_date_all"]["exact_f1"],
  "asAnnotConf",v["conflicting_as_annotated"]["exact_f1"])
for m,v in out["legB"]["models"].items(): print("B",m,v)

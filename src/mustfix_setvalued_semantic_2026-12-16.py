import importlib.util, json, os, random, sys
BASE=os.path.expanduser(".")
os.chdir(BASE); sys.path.insert(0,"src")
spec=importlib.util.spec_from_file_location("ab","src/run_legAB_2026-12-15.py"); ab=importlib.util.module_from_spec(spec); spec.loader.exec_module(ab)
from step1_multipage_smoke import norm, CUAD_SHORT_LABELS
from score_two_tier import canon, NONE
docs=ab.load_all(); gold={}; allans={}
for d in docs:
 for lab,val in d["gold"]:
  k=(d["doc_id"],lab); gold[k]=val; allans[k]=d["all_answers"].get(lab,[val])
k10=[k for k in gold if k[1] in CUAD_SHORT_LABELS]
MODELS={"mini":"openrouter_openai_gpt-5-mini","qwen":"openrouter_qwen_qwen3-235b-a22b-2507","flash":"openrouter_google_gemini-3-flash-preview","haiku":"openrouter_anthropic_claude-haiku-4.5","sonnet":"openrouter_anthropic_claude-sonnet-4.5","gpt5":"openrouter_openai_gpt-5","gemini":"openrouter_google_gemini-3.1-pro-preview"}
def load(stem):
 rows={}
 for line in open(f"results/{stem}_test102_fulltext_schema.jsonl"):
  if line.strip():
   r=json.loads(line); rows.setdefault((r["doc"],r["key"]),r)
 return rows
per={}; scores={}
for m,stem in MODELS.items():
 pred=load(stem); att=tp_e=tp_s=tp_first=0; perdoc={}
 for k in k10:
  r=pred.get(k); p=str(r.get("pred","")) if r else ""
  doc=k[0]; perdoc.setdefault(doc,[0,0,0]) # tp_e, att, gold
  perdoc[doc][2]+=1
  if not p.strip(): continue
  att+=1; perdoc[doc][1]+=1
  e=any(norm(p)==norm(a) for a in allans[k])
  s=e or (canon(p)!=NONE and any(canon(p)==canon(a) for a in allans[k]))
  tp_e+=e; tp_s+=s; tp_first+= norm(p)==norm(gold[k]); perdoc[doc][0]+=e
 f=lambda tp:2*tp/(att+len(k10))
 per[m]=perdoc
 scores[m]={"att":att,"first":round(f(tp_first),4),"exact_set":round(f(tp_e),4),
            "sem_set":round(f(tp_s),4),"gain":round(f(tp_s)-f(tp_e),4)}
 print(m,f"att={att} first={f(tp_first):.4f} exact_set={f(tp_e):.4f} sem_set={f(tp_s):.4f} gain={f(tp_s)-f(tp_e):+.4f} tp_e={tp_e} tp_s={tp_s}")
# paired bootstrap Sonnet-Qwen set exact
doclist=sorted(set(per['sonnet'])|set(per['qwen']))
rng=random.Random(20261215); diffs=[]
for _ in range(10000):
 samp=[rng.choice(doclist) for _ in doclist]
 vals={}
 for m in ('sonnet','qwen'):
  tp=sum(per[m].get(d,[0,0,0])[0] for d in samp); att=sum(per[m].get(d,[0,0,0])[1] for d in samp); g=sum(per[m].get(d,[0,0,0])[2] for d in samp)
  vals[m]=2*tp/(att+g)
 diffs.append(vals['sonnet']-vals['qwen'])
diffs.sort(); print("sonnet-qwen diff CI",diffs[250],diffs[9750])
# CUAD test102, ten short labels; set-valued = matches any annotated span.
# sonnet_qwen_diff_ci: paired document bootstrap, 10,000 resamples, seed 20261215.
out=dict(scores); out["sonnet_qwen_diff_ci"]=[diffs[250],diffs[9750]]
json.dump(out,open("results/mustfix_setvalued_semantic_2026-12-16.json","w"),indent=2)
print("wrote results/mustfix_setvalued_semantic_2026-12-16.json")

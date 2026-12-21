"""Pre-registered paired six-trait analysis. No quality claims on synthetic data."""
from __future__ import annotations
import numpy as np
from aes.data.schema import CRITERIA,SCORE_GRID
from aes.canonical_json import canonical_json_sha256
from aes.rubrics.conditions import CONDITIONS

def _valid(a):
    a=np.asarray(a,dtype=float)
    if a.ndim!=2 or a.shape[1]!=6 or len(a)==0 or not np.isin(a,SCORE_GRID).all():
        raise ValueError("Scores must be a nonempty n×6 matrix on the nine-point grid")
    return a

def qwk(y,p,axis=-2):
    """Moment form of quadratic-weighted kappa, identical to 9×9 weighting.
    The shared scale factor cancels; denominator zero is undefined."""
    y=np.asarray(y,dtype=float);p=np.asarray(p,dtype=float)
    observed=np.mean((y-p)**2,axis=axis)
    expected=np.mean(y*y,axis=axis)+np.mean(p*p,axis=axis)-2*np.mean(y,axis=axis)*np.mean(p,axis=axis)
    return np.divide(expected-observed,expected,out=np.full_like(expected,np.nan,dtype=float),where=expected>1e-12)

def mae(y,p,axis=-2):return np.mean(np.abs(np.asarray(y)-np.asarray(p)),axis=axis)

def _ci(x):
    x=np.asarray(x,dtype=float);valid=np.isfinite(x);undefined=int((~valid).sum())
    # Fail closed for unstable inferential results; include conditional estimate when defined.
    return {"lower":float(np.percentile(x[valid],2.5)) if valid.any() else None,
            "upper":float(np.percentile(x[valid],97.5)) if valid.any() else None,
            "undefined":undefined,"replicates":len(x),"unstable":undefined/len(x)>.01}

def _num(x):return float(x) if np.isfinite(x) else None

def _boot_arrays(y,p,other=None,*,B=10000,seed=2027):
    rng=np.random.default_rng(seed);q=[];a=[];dq=[];da=[]
    for start in range(0,B,128):
        idx=rng.integers(0,len(y),size=(min(128,B-start),len(y)))
        yy=y[idx];pp=p[idx]
        x=qwk(yy,pp);m=mae(yy,pp);q.append(x);a.append(m)
        if other is not None:
            oo=other[idx];dq.append(x-qwk(yy,oo));da.append(mae(yy,oo)-m)
    return np.concatenate(q),np.concatenate(a),np.concatenate(dq) if dq else None,np.concatenate(da) if da else None

def describe(y,p,*,B=10000,seed=2027):
    y=_valid(y);p=_valid(p)
    if y.shape!=p.shape:raise ValueError("Shape mismatch")
    q=qwk(y,p);a=mae(y,p);bq,ba,_,_=_boot_arrays(y,p,B=B,seed=seed)
    traits={}
    for j,c in enumerate(CRITERIA):
        conf=np.zeros((9,9),dtype=int)
        np.add.at(conf,((y[:,j]*2-2).astype(int),(p[:,j]*2-2).astype(int)),1)
        traits[c]={"qwk":_num(q[j]),"qwk_ci":_ci(bq[:,j]),"mae":float(a[j]),"mae_ci":_ci(ba[:,j]),
            "signed_error":float(np.mean(p[:,j]-y[:,j])),
            "rmse":float(np.sqrt(np.mean((p[:,j]-y[:,j])**2))),
            "within_half_point":float(np.mean(np.abs(p[:,j]-y[:,j])<=.5)),
            "exact_agreement":float(np.mean(p[:,j]==y[:,j])),
            "confusion_matrix":conf.tolist()}
    return {"n":len(y),"macro_qwk":_num(q.mean()),"macro_qwk_ci":_ci(bq.mean(axis=1)),
            "macro_mae":float(a.mean()),"macro_mae_ci":_ci(ba.mean(axis=1)),"criteria":traits}

def contrast(y,full,other,*,B=10000,P=10000,bootstrap_seed=2027,perm_seed=2026):
    y=_valid(y);full=_valid(full);other=_valid(other)
    if y.shape!=full.shape or y.shape!=other.shape:raise ValueError("Shape mismatch")
    delta=qwk(y,full)-qwk(y,other);observed=delta.mean()
    md=mae(y,other)-mae(y,full)
    _,_,bq,ba=_boot_arrays(y,full,other,B=B,seed=bootstrap_seed)
    rng=np.random.default_rng(perm_seed);extreme=0;undefined=0
    if np.isfinite(observed):
        for start in range(0,P,128):
            mask=rng.integers(0,2,size=(min(128,P-start),len(y),1),dtype=np.int8).astype(bool)
            d=(qwk(y,np.where(mask,full,other))-qwk(y,np.where(mask,other,full))).mean(axis=1)
            valid=np.isfinite(d);undefined+=int((~valid).sum())
            extreme+=int((d[valid]>=observed-1e-12).sum())+int((~valid).sum())
        p=(1+extreme)/(P+1)
    else:p=None
    return {"n":len(y),"delta_macro_qwk":_num(observed),"delta_qwk_ci":_ci(bq.mean(axis=1)),
        "delta_macro_mae":float(md.mean()),"delta_mae_ci":_ci(ba.mean(axis=1)),
        "p_one_sided":p,"permutation_undefined":undefined,"permutations":P,
        "permutation_unstable":p is None or undefined/P>.01,
        "criteria":{c:{"delta_qwk":_num(delta[i]),"delta_qwk_ci":_ci(bq[:,i]),
                      "delta_mae":float(md[i]),"delta_mae_ci":_ci(ba[:,i])} for i,c in enumerate(CRITERIA)}}

def holm_two(p1,p2):
    vals=[1. if p is None else p for p in (p1,p2)]
    order=sorted(range(2),key=lambda j:vals[j]);out=[None,None];previous=0.
    for rank,j in enumerate(order):
        v=min(1.,(2-rank)*vals[j]);previous=max(previous,v);out[j]=previous
    return [None if p is None else out[i] for i,p in enumerate((p1,p2))]

def analyze(gold:dict,pred:dict,*,B=10000,P=10000,ceiling:dict|None=None)->dict:
    if gold.get("scope")!="test" or pred.get("scope")!="test":raise ValueError("Confirmatory analysis accepts sealed held-out scope only")
    if gold["packet_sha256"]!=pred["packet_sha256"] or gold["criteria"]!=list(CRITERIA) or pred["criteria"]!=list(CRITERIA):
        raise ValueError("Gold/prediction binding mismatch")
    if canonical_json_sha256({k:v for k,v in pred.items() if k!="prediction_sha256"})!=pred.get("prediction_sha256"):
        raise ValueError("Prediction digest mismatch")
    if canonical_json_sha256({k:v for k,v in gold.items() if k!="gold_sha256"})!=gold.get("gold_sha256"):
        raise ValueError("Gold digest mismatch")
    if pred.get("execution_scope")=="kaggle_fallback_300":
        fallback=set(gold.get("kaggle_fallback_keys",[]))
        if len(fallback)!=300 or pred.get("completed_workers")!=[0,1] or not pred.get("operational_fallback_reason"):
            raise ValueError("Unbound fallback analysis")
        gold={**gold,"rows":[r for r in gold["rows"] if r["record_key"] in fallback]}
        if len(gold["rows"])!=300 or not set(gold["repeat_keys"]).issubset(fallback):
            raise ValueError("Fallback gold/repeat mismatch")
    gd={r["record_key"]:r for r in gold["rows"]}
    if len(gd)!=len(gold["rows"]) or not gd:raise ValueError("Duplicate/empty gold keys")
    keys=sorted(gd);Y=_valid([gd[k]["scores"] for k in keys])
    table={}
    for row in pred["rows"]:
        k=row["record_key"];c=row["condition"];r=row["repeat"]
        if k not in gd or c not in CONDITIONS or r not in (1,2,3) or (k,c,r) in table:
            raise ValueError("Prediction key not in frozen schedule or duplicate")
        if row["eligible"]:_valid([row["scores"]])
        elif row["scores"] is not None:raise ValueError("Ineligible prediction has scores")
        table[k,c,r]=row
    if any((k,c,1) not in table for k in keys for c in CONDITIONS):
        raise ValueError("Missing scheduled first-run rows: consolidate before analysis")
    repeat2={k for k,c,r in table if r==2};repeat3={k for k,c,r in table if r==3}
    if repeat2!=repeat3 or repeat2!=set(gold["repeat_keys"]) or not repeat2 or any((k,c,r) not in table for k in repeat2 for c in CONDITIONS for r in (2,3)):
        raise ValueError("Repeat schedule incomplete")
    def eligible(c,r=1):return {k for k in keys if (k,c,r) in table and table[k,c,r]["eligible"]}
    def arrays(ks,*arms):
        chosen=sorted(ks)
        return (np.array([gd[k]["scores"] for k in chosen],float),*(np.array([table[k,c,r]["scores"] for k in chosen],float) for c,r in arms))
    condition={};errors={}
    for c in CONDITIONS:
        ks=eligible(c);n=len(ks);selected=[table[k,c,1] for k in sorted(ks)]
        residuals=[abs(float(table[k,c,1]["scores"][j])-float(gd[k]["scores"][j])) for k in ks for j in range(6)]
        err_sum=sum(residuals);missing=(len(keys)-n)*6
        condition[c]={"scheduled":len(keys),"eligible":n,"coverage":n/len(keys),
            "metrics":describe(*arrays(ks,(c,1)),B=B) if n else None,
            "fixed_denominator_mae_bounds":[err_sum/(6*len(keys)),(err_sum+4*missing)/(6*len(keys))],
            "schema_compliant":sum(r["schema_compliant"] for r in selected),
            "all_evidence_exact":sum(bool(r["evidence_exact"] and all(r["evidence_exact"])) for r in selected)}
        levels={}
        for j,t in enumerate(CRITERIA):
            levels[t]={}
            for s in SCORE_GRID:
                base=[k for k in keys if gd[k]["scores"][j]==s];ok=[k for k in base if k in ks]
                levels[t][str(s)]={"scheduled":len(base),"eligible":len(ok),"mae":float(np.mean([abs(table[k,c,1]["scores"][j]-s) for k in ok])) if ok else None,
                    "signed_error":float(np.mean([table[k,c,1]["scores"][j]-s for k in ok])) if ok else None}
        errors[c]=levels
    comparisons={}
    for c in ("names","shuffled"):
        ks=eligible("full")&eligible(c)
        v=contrast(*arrays(ks,("full",1),(c,1)),B=B,P=P) if ks else {"n":0,"p_one_sided":None,"permutation_unstable":True}
        v["paired_coverage"]=len(ks)/len(keys);v["coverage_gate_passed"]=v["paired_coverage"]>=.95
        comparisons["full_vs_"+c]=v
    adjusted=holm_two(*(comparisons["full_vs_"+c]["p_one_sided"] if not comparisons["full_vs_"+c]["permutation_unstable"] else None for c in ("names","shuffled")))
    for c,p in zip(("names","shuffled"),adjusted):
        v=comparisons["full_vs_"+c];v["holm_p"]=p
        v["hypothesis_supported"]=bool(v["coverage_gate_passed"] and p is not None and p<.05 and v.get("delta_macro_qwk",0)>0)
    baseline=np.tile(_valid([gold["mean_baseline"]])[0],(len(keys),1))
    common=set.intersection(*(eligible(c) for c in CONDITIONS))
    common_results={}
    if common:
        yc,*pc=arrays(common,*[(c,1) for c in CONDITIONS])
        common_results={c:describe(yc,p,B=B) for c,p in zip(CONDITIONS,pc)}
        common_results["mean_baseline"]=describe(yc,np.tile(baseline[0],(len(yc),1)),B=B)
    repeats={}
    for c in CONDITIONS:
        pairs={}
        for r in (2,3):
            ks=repeat2&eligible(c,1)&eligible(c,r)
            if ks:
                _,p,q=arrays(ks,(c,1),(c,r));pairs[str(r)]=describe(p,q,B=B)
            else:pairs[str(r)]={"n":0}
        repeats[c]=pairs
    human={"status":"not_available","note":"Published Cohen kappa values are contextual, not comparable QWK. No numeric ceiling claimed."}
    if ceiling is not None:
        # Only candidate-verified rater linkage rows, local and after prediction seal.
        if ceiling.get("packet_sha256")!=gold["packet_sha256"] or ceiling.get("verified_linkage") is not True:
            raise ValueError("Human reliability input not bound to sample")
        matched=ceiling["rows"];seen=set()
        if pred.get("execution_scope")=="kaggle_fallback_300":matched=[r for r in matched if r["record_key"] in gd]
        for r in matched:
            key=r["record_key"]
            if key not in gd or key in seen:raise ValueError("Invalid or duplicate rater linkage key")
            seen.add(key)
        if matched:
            human={"status":"validated_subset","metrics":describe([r["rater1"] for r in matched],[r["rater2"] for r in matched],B=B),
                   "note":"Computed human-human QWK/MAE, not an absolute model ceiling."}
    return {"status":"held_out_analysis","execution_scope":pred.get("execution_scope","single_platform"),"operational_fallback_reason":pred.get("operational_fallback_reason"),"sample_n":len(keys),"criteria":list(CRITERIA),"bootstrap_replicates":B,
        "permutations":P,"primary":comparisons,"conditions":condition,"mean_baseline_all":describe(Y,baseline,B=B),
        "three_arm_complete_n":len(common),"three_arm_complete_sensitivity":common_results,"repeat_subset_n":len(repeat2),
        "repeat_consistency":repeats,"error_by_criterion_gold_level":errors,"human_reference":human}

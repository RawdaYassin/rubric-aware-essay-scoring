#!/usr/bin/env python3
"""Development-only simulation; NOT measured model power or held-out results."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
import numpy as np
from aes.data.loader import load_development_only
from aes.data.schema import CRITERIA
from aes.experiment.analysis import qwk,contrast,holm_two
from aes.data.privacy import write_public_json
p=argparse.ArgumentParser(description=__doc__)
p.add_argument("--output",type=Path,required=True)
p.add_argument("--sizes",default="100,200,300,500")
p.add_argument("--simulations",type=int,default=100)
p.add_argument("--replicates",type=int,default=199)
a=p.parse_args()
if a.simulations<100 or a.replicates<199:p.error("Use at least 100 simulations and 199 Monte Carlo replicates")
sizes=[int(x) for x in a.sizes.split(",")]
if any(n not in (100,200,300,500,750,1000,2571) for n in sizes):p.error("Use preregistered candidate sizes")
Y=load_development_only().development[list(CRITERIA)].to_numpy(dtype=float)
rng=np.random.default_rng(20261221)
def round_scores(x):return np.clip(np.floor(x*2+.5)/2,1,5)
out=[]
for target in (.03,.05,.10):
    # Correlated trait and condition errors around empirical development labels.
    # Choose noise SD from deterministic numerical calibration on development only.
    def correlated(n):
        common=rng.normal(size=(n,1));return .6*common+.8*rng.normal(size=(n,6))
    noise=correlated(len(Y))
    def calibrate(q):
        grid=np.linspace(.15,2.5,160)
        return float(min(grid,key=lambda sd:abs(qwk(Y,round_scores(Y+sd*noise)).mean()-q)))
    base_sd,full_sd=calibrate(.45),calibrate(.45+target)
    for n in sizes:
        successes=[];deltas=[];widths=[]
        for i in range(a.simulations):
            y=Y[rng.integers(0,len(Y),n)]
            shared=correlated(n)
            eps=[.7*shared+np.sqrt(.51)*correlated(n) for _ in range(3)]
            f=round_scores(y+full_sd*eps[0]);c=[round_scores(y+base_sd*e) for e in eps[1:]]
            stats=[contrast(y,f,v,B=a.replicates,P=a.replicates,bootstrap_seed=2027+i,perm_seed=2026+i) for v in c]
            hp=holm_two(*(v["p_one_sided"] for v in stats))
            successes.append(all(p is not None and p<.05 and not v["permutation_unstable"] for p,v in zip(hp,stats)))
            deltas.extend(v["delta_macro_qwk"] for v in stats if v["delta_macro_qwk"] is not None)
            widths.extend((v["delta_qwk_ci"]["upper"]-v["delta_qwk_ci"]["lower"])/2 for v in stats if v["delta_qwk_ci"]["lower"] is not None)
        power=float(np.mean(successes))
        row={"sample_n":n,"target_delta":target,"baseline_noise_sd":base_sd,"full_noise_sd":full_sd,
             "joint_holm_rejection_rate":power,"simulation_mc_se":float(np.sqrt(power*(1-power)/a.simulations)),
             "mean_achieved_delta":float(np.mean(deltas)),"median_delta_ci_half_width":float(np.median(widths))}
        out.append(row);print(row,flush=True)
write_public_json(a.output,{"scope":"development_only_simulation","central_target_delta":.05,"simulation_count":a.simulations,
    "replicates_per_simulation":a.replicates,"seed":20261221,"target_joint_power":.8,"target_half_width":.05,
    "assumptions":"Empirical dev label vectors sampled with replacement; correlated Gaussian noise, rounded/clipped, no missingness; assumed comparator QWK .45; calibration approximate, model errors not measured.",
    "rows":out,"note":"Planning sensitivity only; limited Monte Carlo precision. Final n chosen and justified by candidate before test sampling."})

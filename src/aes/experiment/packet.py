"""Sealed private scorer packet, local gold separation and explicit authorization."""
from __future__ import annotations
import json
from pathlib import Path
from typing import Any
from aes.canonical_json import canonical_json_sha256, sha256_text
from aes.data.schema import CRITERIA, SCORE_GRID, ID_COLUMN, TEXT_COLUMN, PROMPT_COLUMN
from aes.data.sampling import add_proficiency_stratum, build_sample_manifest, verify_manifest, derive_seed
from aes.rubrics.conditions import CONDITIONS, generate_condition_payloads, load_protocol_shuffle_mapping
from aes.scoring.config import build_scoring_configuration
from aes.prompts.templates import PROMPT_VARIANT, prompt_contract_hashes
from aes.backends.hf_models import get_model_spec
from aes.data.privacy import write_private_json

OFFICIAL_RUBRIC_SHA = "889e17b7d8710d4b96f82169c719ef87bf7a12108656d780dafc9cd6c9cd977b"
MODEL_KEY = "qwen3-8b"
SCHEMA = "aes.single_model_packet.v1"

def require_approval(a:dict,scope:str,n:int)->None:
    if scope not in ("development","test") or a.get("scope")!=scope:
        raise ValueError("Approval scope mismatch")
    for k in ("authorized","hosted_processing_approved","license_reviewed",
              "privacy_eligibility_reviewed","rubric_source_reviewed"):
        if a.get(k) is not True: raise ValueError(f"Candidate approval required: {k}")
    if a.get("platform") not in (("private_kaggle","private_kaggle_colab") if scope=="test" else ("private_kaggle",)) or not all(isinstance(a.get(k),str) and a[k].strip() for k in ("candidate","date_cairo","review_notes")):
        raise ValueError("Explicit private hosted processing authorization, candidate, date and review notes required.")
    if type(a.get("sample_n")) is not int or a["sample_n"]!=n:
        raise ValueError("Approved sample size mismatch")
    if scope=="development" and not 20<=n<=30: raise ValueError("Pilot n must be 20–30")
    if scope=="test":
        if n not in (100,200,300,500,750,1000,2571): raise ValueError("Choose a preregistered candidate sample size")
        if a.get("precision_reviewed") is not True or a.get("pilot_reviewed") is not True:
            raise ValueError("Review pilot and power/precision before opening held-out sampling")
        if not a.get("sample_size_rationale"): raise ValueError("Record sample size rationale")
        if a.get("held_out_sampling_authorized") is not True: raise ValueError("Held-out sampling is not authorized")

def validate_screen(screen:dict,batch_size:int)->None:
    spec=get_model_spec(MODEL_KEY)
    if screen.get("status")!="score_feasible" or screen.get("synthetic_only") is not True:
        raise ValueError("Successful synthetic feasibility required")
    if screen.get("model_id")!=spec.model_id or screen.get("revision")!=spec.revision:
        raise ValueError("Screen model revision mismatch")
    if screen.get("prompt_variant")!=PROMPT_VARIANT or screen.get("prompt_hashes")!=prompt_contract_hashes():
        raise ValueError("Screen prompt identity mismatch; set AES_PROMPT_VARIANT before launch")
    runtime=screen.get("runtime",{}).get("configuration_sha256")
    if not isinstance(runtime,str) or len(runtime)!=64 or any(c not in "0123456789abcdef" for c in runtime):raise ValueError("Synthetic runtime identity required")
    if not any(p.get("batch_size")==batch_size and p.get("all_eligible") is True for p in screen.get("profiles",[])):
        raise ValueError("Batch size has not passed the synthetic feasibility screen")

def half_up(value:float)->float:
    from decimal import Decimal, ROUND_HALF_UP
    return float((Decimal(str(float(value)))*2).quantize(Decimal("1"),rounding=ROUND_HALF_UP)/2)

def seal(payload:dict)->dict:
    return {**payload,"packet_sha256":canonical_json_sha256(payload)}

def verify_packet(packet:dict)->None:
    required={"schema","scope","model_key","model_revision","prompt_variant","prompt_hashes",
              "configuration_sha256","rubric","records","repeat_keys","repeat_total_runs","batch_size",
              "workers","manifest_sha256","screen_sha256","screen_runtime_sha256","approval_sha256","sample_n","packet_sha256"}
    if packet.get("workers")==3:required.add("worker_assignments")
    if set(packet)!=required or packet.get("schema")!=SCHEMA: raise ValueError("Packet schema mismatch")
    digest=packet["packet_sha256"]
    if digest!=canonical_json_sha256({k:v for k,v in packet.items() if k!="packet_sha256"}):
        raise ValueError("Packet digest mismatch")
    spec=get_model_spec(MODEL_KEY)
    if packet["model_key"]!=MODEL_KEY or packet["model_revision"]!=spec.revision:
        raise ValueError("Unapproved model")
    if packet["prompt_variant"]!=PROMPT_VARIANT or packet["prompt_hashes"]!=prompt_contract_hashes():
        raise ValueError("Prompt mismatch")
    if packet["scope"] not in ("development","test") or packet["workers"] not in (1,2,3) or packet["batch_size"] not in (1,2,4):
        raise ValueError("Invalid execution configuration")
    recs=packet["records"]
    if not isinstance(recs,list) or len(recs)!=packet["sample_n"] or not recs:
        raise ValueError("Sample size mismatch")
    keys=[]
    for r in recs:
        if set(r)!={"record_key","essay_text","writing_prompt","text_sha256"}:
            raise ValueError("Forbidden or missing packet record fields")
        if any(not isinstance(v,str) or not v.strip() for v in r.values()):
            raise ValueError("Empty or non-string packet field")
        if sha256_text(r["essay_text"])!=r["text_sha256"]: raise ValueError("Essay digest mismatch")
        keys.append(r["record_key"])
    if len(set(keys))!=len(keys): raise ValueError("Duplicate packet keys")
    repeats=packet["repeat_keys"]
    if len(set(repeats))!=len(repeats) or not set(repeats).issubset(keys):
        raise ValueError("Invalid repeat subset")
    if packet["scope"]=="development":
        if not 20<=len(keys)<=30 or repeats or packet["repeat_total_runs"]!=1: raise ValueError("Pilot scope invalid")
    else:
        if packet["repeat_total_runs"]!=3 or not repeats or len(repeats)>50: raise ValueError("Repeat scope invalid")
    if packet["workers"]==3:
        assignment=packet["worker_assignments"]
        if packet["scope"]!="test" or len(keys)!=500 or len(repeats)!=50 or packet["batch_size"]!=1:
            raise ValueError("Three-replica plan requires 500 test essays, 50 repeats, batch 1")
        if set(assignment)!=set(keys) or any(type(w) is not int or w not in (0,1,2) for w in assignment.values()):
            raise ValueError("Invalid worker assignments")
        if [sum(w==i for w in assignment.values()) for i in range(3)]!=[150,150,200]:
            raise ValueError("Expected 150/150/200 distinct essays")
        if [sum(assignment[k]==i for k in repeats) for i in range(3)]!=[25,25,0]:
            raise ValueError("Expected 25/25/0 repeat essays")
    cfg=build_scoring_configuration(packet["rubric"],generate_condition_payloads(packet["rubric"],mapping=load_protocol_shuffle_mapping()),
                                   expected_canonical_rubric_sha256=OFFICIAL_RUBRIC_SHA)
    if cfg.configuration_sha256!=packet["configuration_sha256"]:raise ValueError("Rubric/contract binding mismatch")

def make_packet(frame, development_frame, rubric:dict, *,scope:str,n:int,eligible_ids:list[str],
                approval:dict,screen:dict,batch_size:int,workers:int,repeat_n:int=50)->tuple[dict,dict,dict]:
    require_approval(approval,scope,n);validate_screen(screen,batch_size)
    if workers not in (1,2,3):raise ValueError("Expected one, two, or three workers")
    if workers==3 and (scope!="test" or n!=500 or repeat_n!=50 or batch_size!=1 or approval.get("platform")!="private_kaggle_colab"):
        raise ValueError("Three workers require separately authorized private Kaggle+Colab 500/50/batch1 plan")
    if workers!=3 and approval.get("platform")!="private_kaggle":
        raise ValueError("Single-platform packet requires Kaggle authorization")
    if len(set(eligible_ids))!=len(eligible_ids) or not set(eligible_ids).issubset(set(frame[ID_COLUMN].astype(str))):
        raise ValueError("Eligibility list contains duplicate or wrong-split IDs")
    pool=add_proficiency_stratum(frame[frame[ID_COLUMN].astype(str).isin(eligible_ids)].copy())
    if len(pool)<n:raise ValueError("Not enough reviewed eligible essays")
    strata=[PROMPT_COLUMN,"proficiency_stratum"]
    # For the pilot only, include relative word-length tertiles, using reviewed
    # development essays; final sample uses original prompt/proficiency strata.
    if scope=="development":
        import numpy as np
        lengths=pool[TEXT_COLUMN].map(lambda x:len(x.split()))
        t1,t2=np.quantile(lengths,[1/3,2/3])
        pool["length_bin"]=lengths.map(lambda x:"short" if x<=t1 else "medium" if x<=t2 else "long")
        strata.append("length_bin")
    manifest=build_sample_manifest(pool,n,split=scope,seed=42,strata_columns=strata,
        eligibility="candidate_reviewed_eligible",purpose="development_pilot" if scope=="development" else "held_out_pending_freeze")
    verify_manifest(manifest)
    manifest_digest=manifest["integrity"]["value"]
    chosen=[r["essay_id"] for r in manifest["records"]]
    selected=pool.set_index(pool[ID_COLUMN].astype(str)).loc[chosen].reset_index(drop=True)
    repeat_manifest=None
    repeat_ids=set()
    assignments={}
    partition_manifests={}
    repeat_frame=selected
    if workers==3:
        def draw(part,n,label):
            m=build_sample_manifest(part,n,split=scope,seed=derive_seed(42,label),strata_columns=strata,
                eligibility="candidate_reviewed_eligible",purpose=label)
            verify_manifest(m);partition_manifests[label]=m
            return {r["essay_id"] for r in m["records"]}
        kg_ids=draw(selected,300,"kaggle_fallback_300")
        repeat_frame=selected[selected[ID_COLUMN].astype(str).isin(kg_ids)].copy()
        assignments={str(k):2 for k in selected[ID_COLUMN] if str(k) not in kg_ids}

    if scope=="test":
        if type(repeat_n) is not int or not 1<=repeat_n<=min(n,50):raise ValueError("Repeat subset must be 1–50")
        if approval.get("repeat_subset_n")!=repeat_n: raise ValueError("Repeat subset size not approved")
        repeat_manifest=build_sample_manifest(repeat_frame,repeat_n,split=scope,seed=derive_seed(42,"repeat"),strata_columns=strata,
            eligibility="candidate_reviewed_eligible",purpose="held_out_repeat_subset")
        repeat_ids={r["essay_id"] for r in repeat_manifest["records"]}
    if workers==3:
        rep_pool=repeat_frame[repeat_frame[ID_COLUMN].astype(str).isin(repeat_ids)]
        no_rep=repeat_frame[~repeat_frame[ID_COLUMN].astype(str).isin(repeat_ids)]
        w0_ids=draw(rep_pool,25,"kaggle_gpu0_repeats")|draw(no_rep,125,"kaggle_gpu0_other")
        assignments.update({k:0 if k in w0_ids else 1 for k in kg_ids})
    records=[];gold_rows=[];repeat_keys=[];assignment_keys={}

    for _,row in selected.iterrows():
        original=str(row[ID_COLUMN]); key=sha256_text(manifest_digest+"|"+original)
        essay=str(row[TEXT_COLUMN])
        records.append({"record_key":key,"essay_text":essay,"writing_prompt":str(row[PROMPT_COLUMN]),"text_sha256":sha256_text(essay)})
        gold_rows.append({"record_key":key,"essay_id":original,"scores":[float(row[c]) for c in CRITERIA],
                          "essay_words":len(essay.split()),"stratum":str(row["proficiency_stratum"])})
        if workers==3:assignment_keys[key]=assignments[original]
        if original in repeat_ids: repeat_keys.append(key)
    payloads=generate_condition_payloads(rubric,mapping=load_protocol_shuffle_mapping())
    config=build_scoring_configuration(rubric,payloads,expected_canonical_rubric_sha256=OFFICIAL_RUBRIC_SHA)
    spec=get_model_spec(MODEL_KEY)
    packet=seal({"schema":SCHEMA,"scope":scope,"model_key":MODEL_KEY,"model_revision":spec.revision,
        "prompt_variant":PROMPT_VARIANT,"prompt_hashes":prompt_contract_hashes(),"configuration_sha256":config.configuration_sha256,
        "rubric":rubric,"records":records,"repeat_keys":repeat_keys,"repeat_total_runs":3 if scope=="test" else 1,
        "batch_size":batch_size,"workers":workers,"manifest_sha256":manifest_digest,
        "screen_sha256":canonical_json_sha256(screen),"screen_runtime_sha256":screen["runtime"]["configuration_sha256"],"approval_sha256":canonical_json_sha256(approval),"sample_n":n})
    if workers==3:
        packet=seal({**{k:v for k,v in packet.items() if k!="packet_sha256"},"worker_assignments":assignment_keys})
    verify_packet(packet)
    gold={"packet_sha256":packet["packet_sha256"],"scope":scope,"criteria":list(CRITERIA),"rows":gold_rows,
          "mean_baseline":[half_up(development_frame[c].mean()) for c in CRITERIA],
          "baseline_development_n":len(development_frame),"repeat_keys":repeat_keys}
    if workers==3:gold["kaggle_fallback_keys"]=[k for k,w in assignment_keys.items() if w in (0,1)]
    gold["gold_sha256"]=canonical_json_sha256(gold)
    return packet,gold,{"sample":manifest,"repeat_subset":repeat_manifest,**({"platform_partitions":partition_manifests} if workers==3 else {})}

def verify_freeze(packet:dict,receipt:dict)->None:
    """Test requires candidate's explicit final commit and digest binding."""
    if packet["scope"]!="test": return
    for k in ("authorized","pilot_reviewed","precision_reviewed","analysis_validated","privacy_and_license_cleared",
              "manifest_frozen","no_held_out_predictions_seen"):
        if receipt.get(k) is not True:raise ValueError(f"Final freeze gate not cleared: {k}")
    if receipt.get("packet_sha256")!=packet["packet_sha256"] or receipt.get("manifest_sha256")!=packet["manifest_sha256"]:
        raise ValueError("Final freeze manifest mismatch")
    if not all(isinstance(receipt.get(k),str) and receipt[k].strip() for k in ("candidate","date_cairo")):
        raise ValueError("Named candidate and freeze date required")
    commit=receipt.get("git_commit")
    if not isinstance(commit,str) or len(commit)!=40 or any(c not in "0123456789abcdef" for c in commit):
        raise ValueError("Full Git freeze commit required")
    if receipt.get("minimum_paired_coverage")!=0.95:
        raise ValueError("Coverage threshold must equal registered proposed 0.95")

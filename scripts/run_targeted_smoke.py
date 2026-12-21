#!/usr/bin/env python3
"""T04R: short, synthetic-only, all-arm score and throughput feasibility screen."""
from __future__ import annotations
import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aes.backends.base import BackendRequest, ExecutionStatus, ModelIdentity, messages_from_dicts
from aes.backends.hf_models import get_model_spec
from aes.backends.huggingface import load_huggingface_backend
from aes.benchmark.synthetic import build_synthetic_context
from aes.config import load_protocol
from aes.data.privacy import write_public_json
from aes.prompts.builder import build_prompt, verify_prompt_condition_parity
from aes.prompts.templates import PROMPT_VARIANT, prompt_contract_hashes
from aes.rubrics.conditions import CONDITIONS
from aes.scoring import score_response
from aes.benchmark.plan import APPROVED_SEED, APPROVED_MAX_NEW_TOKENS

def run_screen(backend: Any, *, spec: Any, private_root: Path, batch_sizes: tuple[int,...]=(1,2)) -> dict:
    """No real data, no retries, no scores emitted publicly. Stop on short-case failure."""
    ctx = build_synthetic_context(workload_tokens=(256,1024))
    generation = backend.generation_config(max_new_tokens=APPROVED_MAX_NEW_TOKENS,seed=APPROVED_SEED)
    model = ModelIdentity(spec.model_id,spec.revision)
    private_root.mkdir(parents=True,exist_ok=True)
    if private_root.is_symlink():
        raise ValueError("Private root must not be a symlink")
    requests={}
    for target in (256,1024):
        prompts={}
        for cond in CONDITIONS:
            req=ctx.request(target_tokens=target,condition=cond,repeat=1,model=model,generation=generation)
            prompt=build_prompt(essay_text=req.essay_text,writing_prompt=req.writing_prompt,
                condition=cond,rubric_payload=req.rubric_payload)
            prompts[cond]=prompt
            requests[(target,cond)]=(req,BackendRequest(messages=tuple(messages_from_dicts(prompt.messages)),model=model,generation=generation))
        verify_prompt_condition_parity(prompts)
    def profile(label:str, units:list[tuple[int,str]], size:int)->dict:
        outcomes=[]; started=time.monotonic()
        for i in range(0,len(units),size):
            group=units[i:i+size]
            batch=[requests[u][1] for u in group]
            responses=backend.generate_batch(batch)
            if len(responses)!=len(group):
                raise RuntimeError("Response count mismatch")
            for unit,response in zip(group,responses):
                original, _ = requests[unit]
                result=None
                if response.status is ExecutionStatus.SUCCESS and isinstance(response.raw_text,str):
                    result=score_response(response_text=response.raw_text,essay_text=original.essay_text,
                        condition=original.condition,rubric_payload=original.rubric_payload,configuration=original.configuration)
                eligible=bool(result and result.eligible_for_selection)
                codes=list(result.failure_codes) if result else []
                if response.failure: codes.append(response.failure.code)
                row={"workload_tokens":unit[0],"condition":unit[1],"backend_status":response.status.value,
                     "score_eligible":eligible,"schema_compliant":bool(result and result.all_format_valid),
                     "evidence_exact":bool(result and result.all_evidence_valid),
                     "auxiliary_valid":bool(result and result.all_auxiliary_fields_valid),
                     "input_tokens":response.input_tokens,"output_tokens":response.output_tokens,
                     "latency_seconds":response.latency_seconds,"failure_codes":sorted(set(codes))}
                outcomes.append(row)
                # Synthetic responses only. Private path is outside export.
                target_path=private_root / f"{label}-{unit[0]}-{unit[1]}.json"
                target_path.write_text(json.dumps({"summary":row,"response":response.to_private_dict(),
                    "validation":result.to_private_dict() if result else None},indent=2,ensure_ascii=False))
                print(f"{label} | {unit[0]} | {unit[1]} | eligible={eligible} | {row['failure_codes']}",file=sys.stderr,flush=True)
        elapsed=time.monotonic()-started
        valid=sum(r["score_eligible"] for r in outcomes)
        return {"profile":label,"batch_size":size,"request_count":len(outcomes),
                "eligible_count":valid,"all_eligible":valid==len(units),
                "schema_compliant_count":sum(r["schema_compliant"] for r in outcomes),
                "evidence_exact_count":sum(r["evidence_exact"] for r in outcomes),
                "seconds":elapsed,"usable_requests_per_minute_single_gpu":valid*60/max(elapsed,1e-9),
                "failure_counts":dict(Counter(c for r in outcomes for c in r["failure_codes"])),
                "cases":outcomes}
    short=[(256,c) for c in CONDITIONS]
    long=[(1024,c) for c in CONDITIONS]
    initial=profile("short_gate",short,1)
    profiles=[]
    if initial["all_eligible"]:
        # Reuse the short measurements for the batch-1 profile. Test all arms
        # at the longer length even if larger batch profiles are not available.
        lg=profile("long_gate",long,1)
        p1={"profile":"batch1_combined","batch_size":1,"request_count":6,
            "eligible_count":initial["eligible_count"]+lg["eligible_count"],
            "schema_compliant_count":initial["schema_compliant_count"]+lg["schema_compliant_count"],
            "evidence_exact_count":initial["evidence_exact_count"]+lg["evidence_exact_count"],
            "all_eligible":initial["all_eligible"] and lg["all_eligible"],
            "seconds":initial["seconds"]+lg["seconds"],
            "cases":initial["cases"]+lg["cases"],
            "failure_counts":dict(Counter(initial["failure_counts"])+Counter(lg["failure_counts"]))}
        p1["usable_requests_per_minute_single_gpu"]=60*p1["eligible_count"]/max(p1["seconds"],1e-9)
        profiles.append(p1)
        if p1["all_eligible"]:
            for size in batch_sizes:
                if size!=1: profiles.append(profile(f"batch{size}",short+long,size))
    safe=[p for p in profiles if p["all_eligible"]]
    best=max(safe,key=lambda p:p["usable_requests_per_minute_single_gpu"]) if safe else None
    return {"status":"score_feasible" if best else "not_score_feasible","synthetic_only":True,
            "student_essays_used":False,"quality_metrics_computed":False,"held_out_execution_authorized":False,
            "model_id":spec.model_id,"revision":spec.revision,"prompt_variant":PROMPT_VARIANT,
            "prompt_hashes":prompt_contract_hashes(),"short_gate":initial,"profiles":profiles,
            "recommended_batch_size":best["batch_size"] if best else None,
            "usable_requests_per_minute_single_gpu":best["usable_requests_per_minute_single_gpu"] if best else None,
            "projection_note":"Small synthetic screen, no retries; dual-GPU rates are not measured; dev pilot required."}

def main()->int:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",default="qwen3-8b",choices=("qwen3-8b",))
    p.add_argument("--cache-dir",required=True)
    p.add_argument("--private-root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--batch-sizes",default="1,2")
    args=p.parse_args()
    if os.environ.get("AES_ALLOW_CLOUD_GPU_INSTALL")!="cloud-only":
        p.error("Cloud GPU guard required")
    if load_protocol()["held_out_execution_authorized"] is not False:
        p.error("Synthetic screen requires original held-out lock")
    try: batch_sizes=tuple(int(v) for v in args.batch_sizes.split(","))
    except ValueError: p.error("Invalid batch sizes")
    if len(set(batch_sizes))!=len(batch_sizes) or 1 not in batch_sizes or any(v not in (1,2,4) for v in batch_sizes):
        p.error("Use unique batch sizes 1,2,4 including 1")
    if args.output.is_relative_to(args.private_root) or any(x.casefold() in {"private","raw"} for x in args.output.parts):
        p.error("Aggregate must be outside private output")
    spec=get_model_spec(args.model)
    try:
        backend=load_huggingface_backend(spec,gpu_ids=(0,),execution_mode="replica",
            cache_dir=args.cache_dir,local_files_only=True)
        report=run_screen(backend,spec=spec,private_root=args.private_root,batch_sizes=batch_sizes)
        report["runtime"]=backend.runtime_config.to_dict()
    except Exception as exc:
        # This tool runs only public checkpoints and synthetic text. Preserve
        # chained model exceptions in private diagnostic file; public type only.
        import traceback
        args.private_root.mkdir(parents=True,exist_ok=True)
        (args.private_root/"exception.txt").write_text(traceback.format_exc())
        report={"status":"execution_error","synthetic_only":True,"model_id":spec.model_id,
                "revision":spec.revision,"prompt_variant":PROMPT_VARIANT,"exception_type":type(exc).__name__,
                "failure_code":getattr(exc,"code",None),"student_essays_used":False,
                "held_out_execution_authorized":False}
    write_public_json(args.output,report)
    print(json.dumps(report,ensure_ascii=False))
    return 0 if report["status"]=="score_feasible" else (3 if report["status"]=="not_score_feasible" else 1)

if __name__=="__main__": sys.exit(main())

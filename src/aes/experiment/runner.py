"""Resumable label-free real scoring using the existing T03/T04 pipeline.

Batch staging occurs before T03 replay; each worker has disjoint essay IDs.
No raw response is public. Unknown-completion recovery fails closed.
"""
from __future__ import annotations
import time
from pathlib import Path
from typing import Any
from aes.backends.base import BackendRequest, BackendResponse, ModelIdentity, messages_from_dicts
from aes.benchmark.plan import APPROVED_MAX_NEW_TOKENS, APPROVED_SEED
from aes.benchmark.replay import ReplayBackend, backend_request_key
from aes.benchmark.state import BenchmarkStateStore
from aes.canonical_json import canonical_json_sha256
from aes.data.schema import CRITERIA
from aes.prompts.builder import build_prompt,verify_prompt_condition_parity
from aes.rubrics.conditions import CONDITIONS,generate_condition_payloads,load_protocol_shuffle_mapping
from aes.scoring import ScoringRequest,ScoringConfiguration,build_scoring_configuration,ScoringOrchestrator
from aes.scoring.storage import ScoringResultStore
from aes.experiment.packet import verify_packet,OFFICIAL_RUBRIC_SHA

def schedule(packet:dict,worker:int)->list[tuple[str,str,int]]:
    """Round-robin essays; cyclic arm order by essay index and repeat."""
    if not 0<=worker<packet["workers"]:raise ValueError("Invalid worker")
    units=[]
    for repeat in range(1,packet["repeat_total_runs"]+1):
        for i,row in enumerate(packet["records"]):
            key=row["record_key"]
            assigned=packet["worker_assignments"][key] if packet["workers"]==3 else i%packet["workers"]
            if assigned!=worker or (repeat>1 and key not in packet["repeat_keys"]):continue
            shift=(i+repeat-1)%len(CONDITIONS)
            for c in CONDITIONS[shift:]+CONDITIONS[:shift]:
                units.append((key,c,repeat))
    return units

def run_worker(packet:dict,backend:Any,root:Path,worker:int,*,allow_ambiguous_restart:bool=False)->dict:
    verify_packet(packet)
    units=schedule(packet,worker)
    folder=root/packet["packet_sha256"]/f"worker_{worker}"
    state=BenchmarkStateStore(folder/"batch_state")
    store=ScoringResultStore(folder/"scoring",private_root=True)
    payloads=generate_condition_payloads(packet["rubric"],mapping=load_protocol_shuffle_mapping())
    config=build_scoring_configuration(packet["rubric"],payloads,expected_canonical_rubric_sha256=OFFICIAL_RUBRIC_SHA)
    generation=backend.generation_config(max_new_tokens=APPROVED_MAX_NEW_TOKENS,seed=APPROVED_SEED)
    spec=backend.spec
    if spec.model_id!="Qwen/Qwen3-8B" or spec.revision!=packet["model_revision"]:
        raise ValueError("Runtime checkpoint mismatch")
    if backend.runtime_config.configuration_sha256()!=packet["screen_runtime_sha256"]:raise ValueError("Runtime differs from reviewed synthetic screen")
    identity=ModelIdentity(spec.model_id,spec.revision)
    m={"packet_sha256":packet["packet_sha256"],"worker":worker,"worker_count":packet["workers"],
       "batch_size":packet["batch_size"],"generation_sha256":generation.configuration_sha256(),
       "runtime_sha256":backend.runtime_config.configuration_sha256(),"unit_count":len(units)}
    state.write_manifest(m)
    bykey={r["record_key"]:r for r in packet["records"]}
    rows=[]; started=time.monotonic(); elapsed_all=0.0
    for i in range(0,len(units),packet["batch_size"]):
        group=units[i:i+packet["batch_size"]]
        batch_id=canonical_json_sha256({"worker_manifest":m,"units":group})
        # First build and bind exact requests, even for a resumed completed batch.
        prepared=[]
        for key,c,repeat in group:
            row=bykey[key]
            req=ScoringRequest(dataset_version="ellipse-"+packet["scope"]+"-"+packet["packet_sha256"],
                essay_id=key,essay_text=row["essay_text"],writing_prompt=row["writing_prompt"],
                condition=c,repeat=repeat,rubric_payload=payloads[c],configuration=config,
                model=identity,generation=generation)
            # Same T03 preparation used by existing benchmark replay.
            preparing=ScoringOrchestrator(backend,store)
            ident,_,backend_req,_=preparing._prepare(req)
            prepared.append((req,ident,backend_req))
        ids=[x[1].request_id for x in prepared]
        latest=state.load_cell_result(batch_id)
        if latest is not None:
            if latest.get("request_ids")!=ids or len(latest.get("rows",[]))!=len(ids):
                raise RuntimeError("Completed batch identity mismatch")
            # Reverify sealed T03 persisted results exist and integrity loads.
            for rid,row in zip(ids,latest["rows"]):
                if row.get("request_id")!=rid:raise RuntimeError("Completed row request mismatch")
                checkpoint=store.load_checkpoint(rid)
                if row["eligible"]:
                    if checkpoint.get("status")!="completed":raise RuntimeError("Completed checkpoint mismatch")
                    store.load_result(rid)
                elif checkpoint.get("status")!="failed":raise RuntimeError("Failed checkpoint mismatch")
                store.load_attempts(rid)
            state.clear_cell_responses(batch_id)
            state.clear_cell_inflight(batch_id)
            rows.extend(latest["rows"]);elapsed_all+=latest["elapsed_seconds"];continue
        group_started=time.monotonic()
        staged=state.load_cell_responses(batch_id)
        if staged is None:
            inflight=state.load_cell_inflight(batch_id)
            if inflight is not None:
                if not allow_ambiguous_restart:raise RuntimeError("Unknown batch completion; explicit recovery required")
                state.archive_cell_inflight(batch_id,inflight);state.clear_cell_inflight(batch_id)
            if any(store.request_exists(rid) for rid in ids):
                raise RuntimeError("Scoring attempts exist without initial batch stage; refuse duplicate inference")
            state.write_cell_inflight(batch_id,{"request_ids":ids})
            t=time.monotonic()
            responses=backend.generate_batch([x[2] for x in prepared])
            batch_seconds=time.monotonic()-t
            if len(responses)!=len(ids):raise RuntimeError("Response count mismatch; marker preserved")
            staged={"request_ids":ids,"backend_keys":[backend_request_key(x[2]) for x in prepared],
                    "seconds":batch_seconds,"responses":[r.to_private_dict() for r in responses]}
            state.write_cell_responses(batch_id,staged);state.clear_cell_inflight(batch_id)
        else:
            state.clear_cell_inflight(batch_id)
        if staged.get("request_ids")!=ids or staged.get("backend_keys")!=[backend_request_key(x[2]) for x in prepared] or len(staged["responses"])!=len(ids):
            raise RuntimeError("Staged response identity mismatch")
        batch_rows=[]
        for (key,c,repeat),(req,ident,backend_req),response in zip(group,prepared,staged["responses"]):
            backend_key=backend_request_key(backend_req)
            replay=ReplayBackend({backend_key:BackendResponse.from_private_dict(response)},fallback_backend=backend)
            # First attempt already persisted: consume staged response without a
            # model call so a resumed regeneration uses the live backend, not a duplicate replay.
            if store.load_attempts(ident.request_id): replay.generate(backend_req)
            orchestrator=ScoringOrchestrator(replay,store)
            execution=orchestrator.execute(req,allow_ambiguous_restart=allow_ambiguous_restart)
            if execution.request_id!=ident.request_id:raise RuntimeError("Scoring identity changed")
            selected=execution.selected_result
            entry={"record_key":key,"condition":c,"repeat":repeat,"request_id":ident.request_id,
                "eligible":selected is not None,"scores":[selected.criteria[t].score for t in CRITERIA] if selected else None,
                "confidence":[selected.criteria[t].confidence for t in CRITERIA] if selected else None,
                "evidence_exact":[selected.criteria[t].evidence_valid for t in CRITERIA] if selected else None,
                "schema_compliant":selected.all_format_valid if selected else False,
                "auxiliary_valid":selected.all_auxiliary_fields_valid if selected else False,
                "attempt_count":len(execution.attempts),"regenerations":execution.regeneration_count,
                "transport_retries":execution.transport_retry_count,
                "failure_codes":execution.to_public_dict()["failure_code_counts"]}
            batch_rows.append(entry)
        seconds=time.monotonic()-group_started
        # On resume this excludes prior unrecorded partial wall time, so report as lower bound.
        state.write_cell_result(batch_id,{"request_ids":ids,"rows":batch_rows,"elapsed_seconds":max(seconds,float(staged["seconds"]))})
        state.clear_cell_responses(batch_id);state.clear_cell_inflight(batch_id)
        rows.extend(batch_rows);elapsed_all+=max(seconds,float(staged["seconds"]))
        print(f"Worker {worker}: {len(rows)}/{len(units)} requests | eligible {sum(r['eligible'] for r in rows)}",flush=True)
    if len(rows)!=len(units) or {(r["record_key"],r["condition"],r["repeat"]) for r in rows}!=set(units):
        raise RuntimeError("Worker coverage mismatch")
    out={"worker_manifest":m,"rows":rows,"recorded_seconds_lower_bound":elapsed_all,
         "invocation_seconds":time.monotonic()-started}
    state.write_document("predictions",("predictions.json",),out,immutable=False)
    return out

def consolidate(packet:dict,root:Path,*,fallback_reason:str|None=None)->tuple[dict,dict]:
    verify_packet(packet)
    rows=[];seconds=[];runtime_ids=set();generation_ids=set()
    if fallback_reason is not None and (packet["workers"]!=3 or not fallback_reason.strip()):
        raise ValueError("Fallback permitted only for predesignated Kaggle 300 with an explicit operational reason")
    selected_workers=(0,1) if fallback_reason is not None else tuple(range(packet["workers"]))
    n=300 if fallback_reason is not None else packet["sample_n"]
    for w in selected_workers:
        state=BenchmarkStateStore(root/packet["packet_sha256"]/f"worker_{w}"/"batch_state")
        pred=state.read_document("predictions","predictions.json")
        if pred is None:raise RuntimeError(f"Worker {w} incomplete")
        manifest=pred["worker_manifest"]
        if manifest!=state.load_manifest() or manifest.get("packet_sha256")!=packet["packet_sha256"] or manifest.get("worker")!=w:
            raise RuntimeError("Worker manifest mismatch")
        runtime_ids.add(manifest["runtime_sha256"]);generation_ids.add(manifest["generation_sha256"])
        worker_rows=pred["rows"];units=schedule(packet,w)
        if len(worker_rows)!=len(units) or {(r["record_key"],r["condition"],r["repeat"]) for r in worker_rows}!=set(units):
            raise RuntimeError("Worker prediction coverage mismatch")
        rows.extend(worker_rows); seconds.append(pred["recorded_seconds_lower_bound"])
    if runtime_ids!={packet["screen_runtime_sha256"]} or len(generation_ids)!=1:raise RuntimeError("Worker runtime/generation identities differ")
    per={}
    for c in CONDITIONS:
        group=[r for r in rows if r["condition"]==c and r["repeat"]==1]
        per[c]={"scheduled":len(group),"eligible":sum(r["eligible"] for r in group),
                "schema_compliant":sum(r["schema_compliant"] for r in group),
                "all_evidence_exact":sum(bool(r["evidence_exact"] and all(r["evidence_exact"])) for r in group)}
    first=[r for r in rows if r["repeat"]==1]
    complete_keys=set.intersection(*[{r["record_key"] for r in first if r["condition"]==c and r["eligible"]} for c in CONDITIONS])
    coverage=len(complete_keys)/n
    public={"scope":packet["scope"],"packet_sha256":packet["packet_sha256"],"manifest_sha256":packet["manifest_sha256"],
        "model_key":packet["model_key"],"revision":packet["model_revision"],"prompt_variant":packet["prompt_variant"],
        "screen_sha256":packet["screen_sha256"],"configuration_sha256":packet["configuration_sha256"],
        "sample_n":n,"batch_size":packet["batch_size"],"workers":len(selected_workers),
        "execution_complete":True,"scheduled_requests":len(rows),"eligible_requests":sum(r["eligible"] for r in rows),
        "by_condition_run1":per,"complete_three_arm_count":len(complete_keys),"complete_three_arm_coverage":coverage,
        "pilot_score_gate_passed":packet["scope"]=="development" and coverage>=.95,
        "worker_recorded_seconds_lower_bound":seconds,
        "usable_requests_per_minute_estimate":sum(r["eligible"] for r in rows)*60/max(max(seconds),1e-9),
        "timing_note":"Max recorded worker duration; excludes setup/load; lower-bound if interrupted/resumed, not an exact wall clock.",
        "regenerations":sum(r["regenerations"] for r in rows),"transport_retries":sum(r["transport_retries"] for r in rows),
        "quality_metrics_computed":False}
    predictions={"packet_sha256":packet["packet_sha256"],"scope":packet["scope"],"configuration_sha256":packet["configuration_sha256"],
                 "criteria":list(CRITERIA),"rows":rows}
    if packet["workers"]==3:
        distributed={"execution_scope":"kaggle_fallback_300" if fallback_reason is not None else "full_500",
                     "completed_workers":list(selected_workers),"planned_sample_n":500}
        if fallback_reason is not None:distributed["operational_fallback_reason"]=fallback_reason
        predictions.update(distributed);public.update(distributed)
    predictions["prediction_sha256"]=canonical_json_sha256(predictions)
    return predictions,public

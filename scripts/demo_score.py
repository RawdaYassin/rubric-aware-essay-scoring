#!/usr/bin/env python3
"""Live same-model demo for a NEW synthetic or consented essay; private output."""
import argparse,json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
from aes.experiment.packet import OFFICIAL_RUBRIC_SHA
from aes.backends.hf_models import get_model_spec
from aes.backends.huggingface import load_huggingface_backend
from aes.backends.base import ModelIdentity
from aes.rubrics.conditions import generate_condition_payloads,load_protocol_shuffle_mapping
from aes.scoring import ScoringRequest,ScoringOrchestrator,build_scoring_configuration
from aes.scoring.storage import ScoringResultStore
from aes.canonical_json import sha256_text
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument("--rubric",type=Path,required=True,help="Private canonical rubric JSON")
 p.add_argument("--essay",type=Path,required=True);p.add_argument("--writing-prompt",required=True)
 p.add_argument("--cache-dir",required=True);p.add_argument("--private-root",type=Path,required=True)
 p.add_argument("--condition",choices=("full","names","shuffled"),default="full")
 a=p.parse_args()
 if os.environ.get("AES_ALLOW_CLOUD_GPU_INSTALL")!="cloud-only":p.error("Cloud guard required")
 rubric=json.loads(a.rubric.read_text());payloads=generate_condition_payloads(rubric,mapping=load_protocol_shuffle_mapping())
 cfg=build_scoring_configuration(rubric,payloads,expected_canonical_rubric_sha256=OFFICIAL_RUBRIC_SHA)
 spec=get_model_spec("qwen3-8b")
 backend=load_huggingface_backend(spec,gpu_ids=(0,),execution_mode="replica",cache_dir=a.cache_dir,local_files_only=True)
 essay=a.essay.read_text();r=ScoringRequest(dataset_version="live-demo",essay_id=sha256_text(essay+a.writing_prompt),essay_text=essay,
     writing_prompt=a.writing_prompt,condition=a.condition,repeat=1,rubric_payload=payloads[a.condition],configuration=cfg,
     model=ModelIdentity(spec.model_id,spec.revision),generation=backend.generation_config(max_new_tokens=1024,seed=42))
 result=ScoringOrchestrator(backend,ScoringResultStore(a.private_root,private_root=True)).execute(r)
 if not result.selected_result:
     print(json.dumps(result.to_public_dict(),indent=2));return 2
 print(json.dumps(result.selected_result.to_private_dict(),ensure_ascii=False,indent=2));return 0
if __name__=="__main__":sys.exit(main())

#!/usr/bin/env python3
"""Cloud GPU worker: no access to local gold or source split CSVs."""
import argparse,json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
from aes.experiment.packet import verify_packet,verify_freeze,require_approval
from aes.experiment.runner import run_worker
from aes.canonical_json import canonical_json_sha256
from aes.backends.hf_models import get_model_spec
from aes.backends.huggingface import load_huggingface_backend
from aes.config import load_protocol
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument("--packet",type=Path,required=True);p.add_argument("--authorization",type=Path,required=True)
 p.add_argument("--freeze",type=Path);p.add_argument("--private-root",type=Path,required=True)
 p.add_argument("--cache-dir",required=True);p.add_argument("--worker",type=int,required=True)
 p.add_argument("--platform",choices=("private_kaggle","private_colab"),default="private_kaggle")
 p.add_argument("--allow-ambiguous-restart",action="store_true")
 a=p.parse_args()
 if os.environ.get("AES_ALLOW_CLOUD_GPU_INSTALL")!="cloud-only":p.error("Cloud GPU guard required")
 packet=json.loads(a.packet.read_text());approval=json.loads(a.authorization.read_text())
 verify_packet(packet);require_approval(approval,packet["scope"],packet["sample_n"])
 if canonical_json_sha256(approval)!=packet["approval_sha256"]:p.error("Approval digest mismatch")
 if packet["scope"]=="test":
  if not a.freeze:p.error("Final freeze receipt required")
  verify_freeze(packet,json.loads(a.freeze.read_text()))
 if packet["workers"]==3:
  if approval.get("platform")!="private_kaggle_colab" or a.platform!=("private_colab" if a.worker==2 else "private_kaggle"):p.error("Worker/platform assignment mismatch")
 elif a.platform!="private_kaggle" or approval.get("platform")!="private_kaggle":p.error("Kaggle-only packet")
 if not 0<=a.worker<packet["workers"]:p.error("Invalid worker")
 if load_protocol().get("held_out_execution_authorized") is not False:p.error("Initial protocol was modified")
 backend=load_huggingface_backend(get_model_spec(packet["model_key"]),gpu_ids=(0,),execution_mode="replica",cache_dir=a.cache_dir,local_files_only=True)
 run_worker(packet,backend,a.private_root,a.worker,allow_ambiguous_restart=a.allow_ambiguous_restart)
if __name__=="__main__":main()

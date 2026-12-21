#!/usr/bin/env python3
"""Transfer ONLY integrity-enveloped worker summaries/predictions to local private storage."""
import argparse,json,sys,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
from aes.benchmark.state import BenchmarkStateStore
from aes.experiment.packet import verify_packet
from aes.experiment.runner import schedule
FILES=("worker_manifest.json","predictions.json")
def validate(packet,root,w):
    store=BenchmarkStateStore(root/packet["packet_sha256"]/f"worker_{w}"/"batch_state")
    manifest=store.load_manifest();pred=store.read_document("predictions","predictions.json")
    if not manifest or not pred or pred.get("worker_manifest")!=manifest:raise ValueError("Missing or inconsistent completed worker")
    if manifest.get("packet_sha256")!=packet["packet_sha256"] or manifest.get("worker")!=w or manifest.get("runtime_sha256")!=packet["screen_runtime_sha256"]:raise ValueError("Worker identity mismatch")
    units=schedule(packet,w);rows=pred["rows"]
    if len(rows)!=len(units) or {(x["record_key"],x["condition"],x["repeat"]) for x in rows}!=set(units):raise ValueError("Incomplete worker schedule")
    return store.root
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("export","import"))
    p.add_argument("--packet",type=Path,required=True)
    p.add_argument("--private-root",type=Path,required=True)
    p.add_argument("--workers",required=True,help="Comma-separated worker numbers")
    p.add_argument("--zip",type=Path,required=True)
    a=p.parse_args()
    packet=json.loads(a.packet.read_text());verify_packet(packet)
    workers=[int(x) for x in a.workers.split(",")]
    if not workers or len(set(workers))!=len(workers) or any(w not in range(packet["workers"]) for w in workers):p.error("Invalid worker list")
    if "private" not in a.private_root.resolve().parts and "private" not in a.private_root.name:p.error("Private root required")
    expected={f"{packet['packet_sha256']}/worker_{w}/batch_state/{f}" for w in workers for f in FILES}
    if a.mode=="export":
        if "PRIVATE" not in a.zip.name:p.error("Use a PRIVATE_...zip filename")
        roots={w:validate(packet,a.private_root,w) for w in workers}
        a.zip.parent.mkdir(parents=True,exist_ok=True)
        with zipfile.ZipFile(a.zip,"w",compression=zipfile.ZIP_DEFLATED) as z:
            for w in workers:
                for f in FILES:z.write(roots[w]/f,f"{packet['packet_sha256']}/worker_{w}/batch_state/{f}")
    else:
        # Validate in temporary directory first, then install only verified documents.
        import tempfile,shutil
        with tempfile.TemporaryDirectory(prefix="private_worker_bundle_") as tmp:
            staging=Path(tmp)
            with zipfile.ZipFile(a.zip) as z:
                if len(z.namelist())!=len(expected) or set(z.namelist())!=expected or any(i.file_size>20_000_000 for i in z.infolist()):raise ValueError("Unexpected bundle contents")
                for name in expected:
                    destination=staging/name;destination.parent.mkdir(parents=True,exist_ok=True);destination.write_bytes(z.read(name))
            for w in workers:validate(packet,staging,w)
            for name in expected:
                destination=a.private_root/name
                if not destination.resolve().is_relative_to(a.private_root.resolve()):raise ValueError("Path escape")
                destination.parent.mkdir(parents=True,exist_ok=True)
                if destination.exists() and destination.read_bytes()!=(staging/name).read_bytes():raise ValueError("Conflicting worker artifact")
                if not destination.exists():shutil.copy2(staging/name,destination)
    print({"mode":a.mode,"verified_workers":workers,"packet_sha256":packet["packet_sha256"],"private":True})
if __name__=="__main__":main()

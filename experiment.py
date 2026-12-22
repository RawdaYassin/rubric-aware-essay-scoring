"""Readable reference runner for the frozen schedule (new runs, not archived data)."""
import argparse
import hashlib
import json
from pathlib import Path

from rubric import CONDITIONS, ROOT, digest
from scorer import EssayScorer, REVISION

PACKET_HASH = "18cdaf15c8b01592318a200791e77b65f46303af481d706620bf893f6dce510a"


def schedule(packet, worker):
    """All conditions per essay; cyclic arm order; extra runs only on repeat subset."""
    for repeat in range(1, packet["repeat_total_runs"] + 1):
        for i, record in enumerate(packet["records"]):
            key = record["record_key"]
            if packet["worker_assignments"][key] != worker:
                continue
            if repeat > 1 and key not in packet["repeat_keys"]:
                continue
            shift = (i + repeat - 1) % len(CONDITIONS)
            for condition in CONDITIONS[shift:] + CONDITIONS[:shift]:
                yield record, condition, repeat


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--worker", type=int, choices=(0, 1, 2), required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--cache-dir")
    args = parser.parse_args()
    raw = args.packet.read_bytes()
    if hashlib.sha256(raw).hexdigest() != "ebcd0034b1bf85fc09a54c8105f625c3907f72b171fb06d249c544104cce7a32":
        raise ValueError("Use the original, unchanged private test packet")
    packet = json.loads(raw)
    if packet["packet_sha256"] != PACKET_HASH or digest({k: v for k, v in packet.items() if k != "packet_sha256"}) != PACKET_HASH:
        raise ValueError("Packet digest mismatch")
    if packet["model_revision"] != REVISION or packet["prompt_variant"] != "explicit_json_v2":
        raise ValueError("Model or prompt differs from frozen configuration")

    # New-run output is deliberately separate from the sealed 2026 observations.
    out = ROOT / f"results/private/reference_rerun/worker_{args.worker}"
    out.mkdir(parents=True, exist_ok=True)
    units = list(schedule(packet, args.worker))
    scorer = EssayScorer(packet["rubric"], args.gpu, args.cache_dir)
    for index, (record, condition, repeat) in enumerate(units):
        file = out / f"{index:04d}.json"
        if file.exists():
            # A completed request is not run again.
            continue
        result = scorer.score(record["essay_text"], record["writing_prompt"], condition)
        entry = {"record_key": record["record_key"], "condition": condition,
                 "repeat": repeat, **result}
        temp = file.with_suffix(".tmp")
        temp.write_text(json.dumps(entry, ensure_ascii=False, indent=2, allow_nan=False))
        temp.replace(file)
        print(f"Worker {args.worker}: {index+1}/{len(units)}", flush=True)


if __name__ == "__main__":
    main()

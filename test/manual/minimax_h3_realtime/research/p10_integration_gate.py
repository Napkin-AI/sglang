# SPDX-License-Identifier: Apache-2.0
"""Read-only integration admission and matched complete-MP4 latency ledger."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verified_artifact(root, proof):
    path = root / proof["path"]
    require(
        path.is_file() and digest_file(path) == proof["sha256"],
        "Missing or changed evidence artifact",
    )
    return path


def ledger(bundle, root):
    contract = bundle["contract"]
    require(
        contract["frames"] == 362 and contract["fps"] == 24, "Wrong delivery geometry"
    )
    require(
        contract["width"] == 1344 and contract["height"] == 768, "Wrong delivery canvas"
    )
    require(contract["platform"] in ("A3", "A5"), "Missing target platform")
    require(
        contract["physical_cards"] > 0 and contract["visible_dies"] > 0,
        "Physical cards and visible dies must be separate",
    )
    require(
        contract["runtime_lora"] is False and contract["checkpoint_sha256"],
        "Require verified offline merge",
    )
    require(
        contract["schedule"]
        and contract["encoding"]
        and contract["topology"]
        and contract["prompt_seed_manifest_sha256"],
        "Incomplete matched workload",
    )
    bound = hashlib.sha256(
        json.dumps(contract, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    rows, excluded, failures = [], [], []
    for run in bundle["runs"]:
        require(run["contract_sha256"] == bound, "Unmatched contract")
        require(
            all(type(run[k]) is bool for k in ("warmup", "diagnostic", "profiled")),
            "Missing timing classification",
        )
        require(
            run["source_sha"] == bundle["source_sha"] and run["dirty"] is False,
            "Wrong source or unrecorded patches",
        )
        if run["status"] != "completed":
            failures.append(run)
            continue
        if run["warmup"] or run["diagnostic"] or run["profiled"]:
            excluded.append(run)
            continue
        require(
            run["client_boundary"] == "request_send_to_complete_mp4_received",
            "Wrong timing boundary",
        )
        require(
            isinstance(run["client_e2e_s"], (float, int))
            and math.isfinite(run["client_e2e_s"])
            and run["client_e2e_s"] > 0,
            "Invalid client latency",
        )
        require(
            run["fallback"] is False and run["av_complete"] is True,
            "Fallback or incomplete AV",
        )
        require(
            run["media"]
            == dict(frames=362, fps=24, width=1344, height=768, audio_present=True),
            "Missing actual media verification",
        )
        ranks = run["ranks"]
        require(
            {row["rank"] for row in ranks} == set(range(contract["visible_dies"]))
            and len(ranks) == contract["visible_dies"],
            "Missing/duplicate rank evidence",
        )
        for rank in ranks:
            require(
                rank["scheduler_updates"] == contract["scheduler_updates"]
                and rank["dit_evaluations"] == contract["dit_evaluations"],
                "Wrong actual NFE",
            )
            require(
                rank["precision"] and rank["kernels"] and rank["peak_hbm_bytes"] > 0,
                "Missing actual precision/kernel/memory evidence",
            )
        audio_hashes = set()
        for rank in ranks:
            audio = rank["audio_receipt"]
            require(
                audio["request_id"] == run["request_id"] and audio["status"] == "pass",
                "Missing/stale rank-local audio receipt",
            )
            require(
                audio["owner_rank"] == contract["audio_owner_rank"]
                and len(audio["pcm_sha256"]) == 64,
                "Wrong audio ownership or hash",
            )
            audio_hashes.add(audio["pcm_sha256"])
        require(len(audio_hashes) == 1, "Rank-local audio mismatch")
        require(run["artifacts"], "No raw artifacts")
        for proof in run["artifacts"]:
            verified_artifact(root, proof)
        rows.append(run)
    require(len(rows) >= 3, "Need at least three warm unprofiled complete repeats")
    samples = [row["client_e2e_s"] for row in rows]
    duration = 362 / 24
    return dict(
        source_sha=bundle["source_sha"],
        contract_sha256=bound,
        raw_samples_s=samples,
        stage_observations=[
            dict(
                request_id=row["request_id"],
                stages=row.get("stages"),
                semantics="reported intervals retained separately; no concurrent-stage sum",
            )
            for row in rows
        ],
        median_s=median(samples),
        min_s=min(samples),
        max_s=max(samples),
        rtf=median(samples) / duration,
        gap_to_15s=median(samples) - 15,
        failure_count=len(failures),
        failures=failures,
        excluded=excluded,
        completed_count=len(rows),
        failure_rate=len(failures) / (len(failures) + len(rows)),
        peak_hbm_per_rank={
            str(rank): max(
                next(
                    item["peak_hbm_bytes"]
                    for item in row["ranks"]
                    if item["rank"] == rank
                )
                for row in rows
            )
            for rank in range(contract["visible_dies"])
        },
        target_status="pending quality acceptance; A3 never establishes A5 target",
    )


def admit(inventory, package, bundle, baseline, quality, root):
    pin = inventory["packages"][package]
    require(package not in ("P07", "P08"), "Excluded/blocked package")
    require(
        bundle["source_sha"] == pin["sha"], "Evidence does not match candidate commit"
    )
    candidate = ledger(bundle, root)
    reference = ledger(baseline, root)
    require(
        candidate["contract_sha256"] == reference["contract_sha256"],
        "Baseline/candidate workload mismatch",
    )
    require(
        quality["accepted"] is True and quality["reviewer"] and quality["protocol"],
        "No explicit quality acceptance",
    )
    require(
        quality["candidate_bundle_sha256"]
        == hashlib.sha256(
            json.dumps(bundle, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        "Stale quality receipt",
    )
    require(
        quality["baseline_bundle_sha256"]
        == hashlib.sha256(
            json.dumps(baseline, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        "Stale baseline quality receipt",
    )
    require(
        not candidate["failures"] and not reference["failures"],
        "Unresolved failures prevent integration",
    )
    require(
        candidate["median_s"] < reference["median_s"],
        "No measured client latency benefit; evaluate memory-only tradeoff separately",
    )
    return dict(
        package=package,
        sha=pin["sha"],
        eligible_for_review=True,
        auto_merge=False,
        candidate=candidate,
        baseline=reference,
        quality=quality,
        interaction_validation_required=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--quality", type=Path)
    parser.add_argument("--package")
    parser.add_argument(
        "--inventory",
        type=Path,
        default=Path(__file__).with_name("P10_SOURCE_INVENTORY.json"),
    )
    args = parser.parse_args()
    bundle = json.loads(args.bundle.read_text())
    if args.package:
        require(
            args.baseline and args.quality,
            "Admission needs baseline and quality receipt",
        )
        report = admit(
            json.loads(args.inventory.read_text()),
            args.package,
            bundle,
            json.loads(args.baseline.read_text()),
            json.loads(args.quality.read_text()),
            args.bundle.parent,
        )
    else:
        report = ledger(bundle, args.bundle.parent)
    print(json.dumps(report, indent=2))

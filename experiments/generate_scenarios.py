"""Generate deterministic, leakage-free train/validation/test scenario manifests."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random

from packet_backend.orbital_workloads import STATIONS


def _build_variant(
    *,
    family: str,
    seed: int,
    orbital_start_s: float,
    scale: float,
    duration_s: float,
    ctrl_deadline_s: float,
    rt_deadline_s: float,
    ground_cap_bps: int,
    isl_cap_bps: int,
    queue_packets: int,
    burst: bool = False,
) -> dict:
    rng = random.Random(seed)
    base_flows = [
        ("CONTROL", "GS_INDIA", "GS_AUSTRALIA", 0.5, 128),
        ("REALTIME", "GS_INDIA", "GS_USA", 1.5, 800),
        ("BULK", "GS_USA", "GS_BRAZIL", 3.0, 1200),
        ("BULK", "GS_BRAZIL", "GS_AUSTRALIA", 3.0, 1200),
        ("BULK", "GS_INDIA", "GS_USA", 2.0, 1200),
    ]
    flows = []
    for ftype, src, dst, mbps, sz in base_flows:
        dl = ctrl_deadline_s if ftype == "CONTROL" else (rt_deadline_s if ftype == "REALTIME" else None)
        flows.append({
            "flow_id": len(flows) + 1,
            "flow_type": ftype,
            "protocol": "udp",
            "src": src,
            "dst": dst,
            "start_time": round(0.5 + rng.uniform(0.0, 0.005), 6),
            "end_time": round(duration_s - 0.5, 6),
            "packet_size_bytes": sz,
            "data_rate_bps": int(mbps * scale * 1e6),
            **({"deadline_s": dl} if dl is not None else {}),
        })

    if burst:
        for start in (duration_s * 0.3, duration_s * 0.6):
            flows.append({
                "flow_id": len(flows) + 1,
                "flow_type": "CONTROL",
                "protocol": "udp",
                "src": "GS_INDIA",
                "dst": "GS_AUSTRALIA",
                "start_time": round(start, 6),
                "end_time": round(min(start + 0.3, duration_s - 0.1), 6),
                "packet_size_bytes": 128,
                "data_rate_bps": int(2.5 * 1e6),
                "deadline_s": ctrl_deadline_s,
            })
            flows.append({
                "flow_id": len(flows) + 1,
                "flow_type": "REALTIME",
                "protocol": "udp",
                "src": "GS_INDIA",
                "dst": "GS_USA",
                "start_time": round(start, 6),
                "end_time": round(min(start + 0.3, duration_s - 0.1), 6),
                "packet_size_bytes": 800,
                "data_rate_bps": int(3.5 * 1e6),
                "deadline_s": rt_deadline_s,
            })

    return {
        "schema_version": 1,
        "epoch": "2025-01-01T00:00:00+00:00",
        "seed": seed,
        "duration_s": duration_s,
        "orbital_start_s": orbital_start_s,
        "step_s": 0.1,
        "control_interval_s": 0.05,
        "allow_ground_transit": False,
        "record_control_details": False,
        "constellation": {"n_planes": 10, "sats_per_plane": 20, "inclination": 53, "altitude_km": 550},
        "links": {
            "isl_max_km": 5000,
            "min_elev_deg": 5,
            "iol_cone_deg": 60,
            "enable_iol": False,
            "isl_capacity_bps": isl_cap_bps,
            "ground_capacity_bps": ground_cap_bps,
            "ground_links_per_station": 2,
            "ground_beams_per_satellite": 2,
            "isl_terminals_per_satellite": 4,
            "ground_acquisition_s": 0.15,
            "isl_acquisition_s": 1.0,
            "ground_hysteresis_deg": 0.5,
            "ground_min_dwell_s": 0.5,
            "initial_links_ready": True,
        },
        "ground_stations": [list(s) for s in STATIONS],
        "network": {"queue_packets": queue_packets, "mtu_bytes": 9000, "ttl": 32},
        "qos": {
            "scheduler": "hybrid_edf_drr",
            "targets": {
                "CONTROL": {"deadline_s": ctrl_deadline_s},
                "REALTIME": {"deadline_s": rt_deadline_s},
                "BULK": {"min_goodput_bps": 20000},
            },
        },
        "flows": flows,
        "prediction": {"queue_horizon_s": 0.1, "orbital_horizon_s": 0.5, "orbital_step_s": 0.1, "link_guard_s": 0.05},
        "_meta": {"family": family},
    }


def generate_splits(output_dir: Path, n_train: int = 20, n_val: int = 6, n_test: int = 6) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Disjoint orbital start windows & seed ranges prevent train/val/test leakage
    split_specs = {
        "train": (n_train, 1000, 0.0, 40.0),
        "val": (n_val, 5000, 100.0, 140.0),
        "test": (n_test, 9000, 200.0, 240.0),
    }

    families = [
        ("low_feasible", 0.5, 5.0, 0.075, 0.100, 2_000_000, 10_000_000, 40, False),
        ("nominal", 1.0, 5.0, 0.075, 0.100, 2_000_000, 10_000_000, 40, False),
        ("burst", 0.6, 5.0, 0.075, 0.100, 2_000_000, 10_000_000, 40, True),
        ("handover", 0.9, 5.0, 0.075, 0.100, 2_000_000, 10_000_000, 40, False),
        ("overload", 1.6, 5.0, 0.075, 0.100, 2_000_000, 10_000_000, 40, False),
    ]

    manifest = {"splits": {}, "hashes": {}}
    seen_hashes = set()

    for split_name, (count, seed_base, orb_lo, orb_hi) in split_specs.items():
        split_dir = output_dir / split_name
        split_dir.mkdir(parents=True, exist_ok=True)
        entries = []
        rng = random.Random(seed_base)
        for i in range(count):
            fam, scale, dur, c_dl, r_dl, g_cap, i_cap, q_pkts, is_burst = families[i % len(families)]
            seed = seed_base + i
            orb_start = round(rng.uniform(orb_lo, orb_hi), 2)
            cfg = _build_variant(
                family=fam,
                seed=seed,
                orbital_start_s=orb_start,
                scale=scale,
                duration_s=dur,
                ctrl_deadline_s=c_dl,
                rt_deadline_s=r_dl,
                ground_cap_bps=g_cap,
                isl_cap_bps=i_cap,
                queue_packets=q_pkts,
                burst=is_burst,
            )
            meta = cfg.pop("_meta")
            raw_bytes = json.dumps(cfg, sort_keys=True).encode()
            h = hashlib.sha256(raw_bytes).hexdigest()
            assert h not in seen_hashes, f"Duplicate scenario hash across splits: {h}"
            seen_hashes.add(h)

            fname = f"{split_name}_{i:03d}_{fam}.json"
            fpath = split_dir / fname
            fpath.write_text(json.dumps(cfg, indent=2) + "\n")
            entries.append({"id": f"{split_name}_{i:03d}", "family": fam, "seed": seed, "orbital_start_s": orb_start, "path": str(fpath), "sha256": h})

        manifest["splits"][split_name] = entries
        manifest["hashes"][split_name] = [e["sha256"] for e in entries]

    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description="Generate leakage-free train/val/test scenario manifests")
    parser.add_argument("--output-dir", type=Path, default=Path("scenarios/v2_splits"))
    parser.add_argument("--n-train", type=int, default=20)
    parser.add_argument("--n-val", type=int, default=6)
    parser.add_argument("--n-test", type=int, default=6)
    args = parser.parse_args()
    m = generate_splits(args.output_dir, args.n_train, args.n_val, args.n_test)
    print(f"Generated splits in {args.output_dir}: train={len(m['splits']['train'])}, val={len(m['splits']['val'])}, test={len(m['splits']['test'])}")


if __name__ == "__main__":
    main()

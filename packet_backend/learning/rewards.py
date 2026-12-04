"""Packet-outcome reward computation from authoritative LEO6 engine telemetry."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict


@dataclass
class RewardConfig:
    mode: str = "shaped"  # "shaped" or "pure_bulk"
    w_ctrl: float = 4.0
    w_rt: float = 3.0
    w_bulk: float = 1.0
    w_loss: float = 2.0
    w_churn: float = 0.1
    w_util: float = 0.05
    ref_ctrl_packets: float = 50.0
    ref_rt_packets: float = 20.0
    ref_bulk_bytes: float = 250_000.0
    ref_loss_packets: float = 50.0
    ref_dt: float = 0.05


def compute_packet_reward(
    prev_obs: dict[str, Any],
    curr_obs: dict[str, Any],
    prev_routes: dict | None,
    curr_routes: dict,
    dt: float,
    cfg: RewardConfig | None = None,
) -> tuple[float, Dict[str, float]]:
    """Compute step reward from unique destination deliveries, drops, churn, and utilization.

    Uses authoritative LEO6 `flow_telemetry` monotonic counters rather than intermediate
    link service or estimated route delays.
    """
    cfg = cfg or RewardConfig()
    prev_ft = prev_obs.get("flow_telemetry", {})
    curr_ft = curr_obs.get("flow_telemetry", {})

    d_on_time_ctrl = 0
    d_on_time_rt = 0
    d_bulk_bytes = 0
    d_dropped = 0
    d_expired = 0

    for fid, cf in curr_ft.items():
        pf = prev_ft.get(fid, {})
        cid = cf["class_id"]
        on_t = max(0, cf["on_time"] - pf.get("on_time", 0))
        drp = max(0, cf["udp_dropped"] - pf.get("udp_dropped", 0))
        exp = max(0, cf["deadline_expired"] - pf.get("deadline_expired", 0))
        d_dropped += drp
        d_expired += exp

        if cid == 0:
            d_on_time_ctrl += on_t
        elif cid == 1:
            d_on_time_rt += on_t
        elif cid == 2:
            d_udp_b = max(0, cf["udp_delivered_bytes"] - pf.get("udp_delivered_bytes", 0))
            d_tcp_b = max(0, cf["tcp_delivered_bytes"] - pf.get("tcp_delivered_bytes", 0))
            d_bulk_bytes += d_udp_b + d_tcp_b

    # Normalized terms using fixed reference scales
    s_ctrl = d_on_time_ctrl / max(cfg.ref_ctrl_packets, 1.0)
    s_rt = d_on_time_rt / max(cfg.ref_rt_packets, 1.0)
    g_bulk = d_bulk_bytes / max(cfg.ref_bulk_bytes, 1.0)
    loss_norm = (d_dropped + 0.5 * d_expired) / max(cfg.ref_loss_packets, 1.0)

    # Route churn: fraction of shared keys that changed next-hop
    churn_frac = 0.0
    if prev_routes:
        shared = set(prev_routes.keys()) & set(curr_routes.keys())
        if shared:
            changed = sum(1 for k in shared if prev_routes[k] != curr_routes[k])
            churn_frac = changed / len(shared)

    # Queue/utilization proxy: mean queue occupancy ratio across active links
    queues = curr_obs.get("queues", [])
    links_by_id = {l["id"]: l for l in curr_obs.get("links", [])}
    util_vals = []
    for q in queues:
        edge = links_by_id.get(q["link_id"])
        if edge:
            util_vals.append(q["packets"] / max(edge.get("queue_packets", 40), 1))
    util_norm = float(sum(util_vals) / len(util_vals)) if util_vals else 0.0

    if cfg.mode == "pure_bulk":
        reward = cfg.w_bulk * g_bulk - cfg.w_loss * loss_norm
    else:
        reward = (
            cfg.w_ctrl * s_ctrl
            + cfg.w_rt * s_rt
            + cfg.w_bulk * g_bulk
            - cfg.w_loss * loss_norm
            - cfg.w_churn * churn_frac
            - cfg.w_util * util_norm
        )

    terms = {
        "r_total": float(reward),
        "r_ctrl_term": float(cfg.w_ctrl * s_ctrl),
        "r_rt_term": float(cfg.w_rt * s_rt),
        "r_bulk_term": float(cfg.w_bulk * g_bulk),
        "r_loss_term": float(-cfg.w_loss * loss_norm),
        "r_churn_term": float(-cfg.w_churn * churn_frac),
        "r_util_term": float(-cfg.w_util * util_norm),
        "delta_on_time_ctrl": float(d_on_time_ctrl),
        "delta_on_time_rt": float(d_on_time_rt),
        "delta_bulk_bytes": float(d_bulk_bytes),
        "delta_udp_dropped": float(d_dropped),
        "delta_deadline_expired": float(d_expired),
        "churn_frac": float(churn_frac),
    }
    return float(reward), terms

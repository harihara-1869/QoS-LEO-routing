"""Packet-outcome reward computation from authoritative LEO6 engine telemetry."""
from __future__ import annotations

from dataclasses import dataclass
import math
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
    # V2-only terms: all default to zero so the frozen V1 reward is unchanged.
    w_deadline_violation: float = 0.0
    w_tardiness: float = 0.0
    w_bulk_starvation: float = 0.0
    ref_tardy_ctrl_packets: float = 50.0
    ref_tardy_rt_packets: float = 20.0
    ref_tardiness_s: float = 0.1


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
    d_ctrl_violations = 0
    d_rt_violations = 0
    predicted_tardiness_ctrl = 0.0
    predicted_tardiness_rt = 0.0
    bulk_starvation = 0.0
    bulk_starvation_flows = 0

    for fid, cf in curr_ft.items():
        pf = prev_ft.get(fid, {})
        cid = cf["class_id"]
        on_t = max(0, cf["on_time"] - pf.get("on_time", 0))
        drp = max(0, cf["udp_dropped"] - pf.get("udp_dropped", 0))
        exp = max(0, cf["deadline_expired"] - pf.get("deadline_expired", 0))
        late = max(0, cf.get("late", 0) - pf.get("late", 0))
        deadline_drop = max(0, cf.get("deadline_dropped", 0) - pf.get("deadline_dropped", 0))
        d_dropped += drp
        d_expired += exp
        if cid == 0:
            d_ctrl_violations += late + deadline_drop + exp
        elif cid == 1:
            d_rt_violations += late + deadline_drop + exp

        if cid == 0:
            d_on_time_ctrl += on_t
        elif cid == 1:
            d_on_time_rt += on_t
        elif cid == 2:
            d_udp_b = max(0, cf["udp_delivered_bytes"] - pf.get("udp_delivered_bytes", 0))
            d_tcp_b = max(0, cf["tcp_delivered_bytes"] - pf.get("tcp_delivered_bytes", 0))
            # The engine's generic `received` counter includes both UDP and TCP.
            # Thus `tcp_delivered_bytes` mirrors UDP payload for UDP flows; count
            # exactly one authoritative byte counter per flow.
            is_udp = cf.get("udp_generated", 0) > 0 or pf.get("udp_generated", 0) > 0
            delivered_bulk_bytes = d_udp_b if is_udp else d_tcp_b
            d_bulk_bytes += delivered_bulk_bytes
            # Explicit minimum-service term prevents the zero-multiplier Bulk CMDP critic from being inert.
            flow = next((f for f in curr_obs.get("active_flows", []) if f["id"] == int(fid)), None)
            if flow is not None and float(flow.get("min_goodput_bps") or 0.0) > 0.0 and dt > 0.0:
                accepted = cf.get("tcp_accepted_bytes", 0)
                completed = (flow.get("protocol") == "tcp" and accepted > 0
                             and cf["tcp_delivered_bytes"] >= accepted)
                if not completed:
                    achieved = delivered_bulk_bytes * 8.0 / dt
                    min_rate = float(flow["min_goodput_bps"])
                    bulk_starvation += max(0.0, min_rate - achieved) / min_rate
                    bulk_starvation_flows += 1

    # Normalized terms using fixed reference scales
    s_ctrl = d_on_time_ctrl / max(cfg.ref_ctrl_packets, 1.0)
    s_rt = d_on_time_rt / max(cfg.ref_rt_packets, 1.0)
    g_bulk = d_bulk_bytes / max(cfg.ref_bulk_bytes, 1.0)
    loss_norm = (d_dropped + 0.5 * d_expired) / max(cfg.ref_loss_packets, 1.0)

    # Estimate normalized packet tardiness from the causal route/queue snapshot that selected
    # this action. The LEO6 state protocol reports late counts but not excess delay per datagram.
    # V2 therefore combines exact counter-based violations with this auditable latency proxy.
    if cfg.w_tardiness:
        predicted_tardiness_ctrl, predicted_tardiness_rt = _predicted_packet_tardiness(
            prev_obs, curr_obs, curr_routes, dt, cfg.ref_tardiness_s
        )
    tardiness_norm = (predicted_tardiness_ctrl / max(cfg.ref_tardy_ctrl_packets, 1.0)
                      + predicted_tardiness_rt / max(cfg.ref_tardy_rt_packets, 1.0))
    violation_norm = (d_ctrl_violations / max(cfg.ref_ctrl_packets, 1.0)
                      + d_rt_violations / max(cfg.ref_rt_packets, 1.0))
    starvation_norm = bulk_starvation / max(bulk_starvation_flows, 1)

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
            - cfg.w_deadline_violation * violation_norm
            - cfg.w_tardiness * tardiness_norm
            - cfg.w_bulk_starvation * starvation_norm
        )

    terms = {
        "r_total": float(reward),
        "r_ctrl_term": float(cfg.w_ctrl * s_ctrl),
        "r_rt_term": float(cfg.w_rt * s_rt),
        "r_bulk_term": float(cfg.w_bulk * g_bulk),
        "r_loss_term": float(-cfg.w_loss * loss_norm),
        "r_churn_term": float(-cfg.w_churn * churn_frac),
        "r_util_term": float(-cfg.w_util * util_norm),
        "r_deadline_violation_term": float(-cfg.w_deadline_violation * violation_norm),
        "r_tardiness_term": float(-cfg.w_tardiness * tardiness_norm),
        "r_bulk_starvation_term": float(-cfg.w_bulk_starvation * starvation_norm),
        "delta_on_time_ctrl": float(d_on_time_ctrl),
        "delta_on_time_rt": float(d_on_time_rt),
        "delta_bulk_bytes": float(d_bulk_bytes),
        "delta_udp_dropped": float(d_dropped),
        "delta_deadline_expired": float(d_expired),
        "delta_ctrl_violations": float(d_ctrl_violations),
        "delta_rt_violations": float(d_rt_violations),
        "normalized_predicted_tardiness": float(tardiness_norm),
        "bulk_starvation_norm": float(starvation_norm),
        "churn_frac": float(churn_frac),
    }
    return float(reward), terms


def _predicted_packet_tardiness(prev_obs, curr_obs, routes, dt, scale_s):
    import math

    queues = {(q["link_id"], q["direction"]): q.get("classes", {}) for q in prev_obs.get("queues", [])}
    links = {(e["a"], e["b"]): (e, 0) for e in prev_obs.get("links", [])}
    links.update({(e["b"], e["a"]): (e, 1) for e in prev_obs.get("links", [])})
    telemetry = curr_obs.get("flow_telemetry", {})
    previous = prev_obs.get("flow_telemetry", {})
    tardiness = {0: 0.0, 1: 0.0}
    for flow in prev_obs.get("active_flows", []):
        cid = int(flow["class_id"])
        deadline = flow.get("deadline_s")
        if cid not in tardiness or not deadline:
            continue
        fid = flow["id"]
        generated = max(0, telemetry.get(fid, {}).get("udp_generated", 0)
                        - previous.get(fid, {}).get("udp_generated", 0))
        if not generated:
            continue
        node, delay, visited = flow["src"], 0.0, {flow["src"]}
        while node != flow["dst"]:
            nxt = routes.get((cid, node, flow["dst"]))
            if nxt is None or nxt in visited or (node, nxt) not in links:
                delay = math.inf
                break
            edge, direction = links[node, nxt]
            cdata = queues.get((edge["id"], direction), {})
            class_names = ("CONTROL", "REALTIME", "BULK")
            own = float(cdata.get(class_names[cid], {}).get("bytes", 0))
            higher = sum(float(cdata.get(class_names[i], {}).get("bytes", 0)) for i in range(cid))
            curr_q = {(q["link_id"], q["direction"]): q.get("classes", {})
                      for q in curr_obs.get("queues", [])}.get((edge["id"], direction), {})
            higher_bps = sum(max(0.0, float(curr_q.get(class_names[i], {}).get("arrived_bytes", 0))
                                  - float(cdata.get(class_names[i], {}).get("arrived_bytes", 0))) * 8 / max(dt, 1e-9)
                             for i in range(cid))
            capacity = max(float(edge["capacity_bps"]), 1.0)
            service = capacity if cid == 0 else max(capacity * .1, capacity - higher_bps)
            wire = float(flow.get("size", 1000)) + 30
            delay += float(edge.get("applied_delay_s", edge.get("delay_s", 0))) + (own + higher + wire) * 8 / max(service, 1.0)
            node = nxt
            visited.add(node)
        amount = max(0.0, delay - float(deadline)) / max(float(deadline), scale_s, 1e-6)
        tardiness[cid] += generated * min(amount, 10.0)
    return tardiness[0], tardiness[1]

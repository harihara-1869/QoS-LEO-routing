"""CMDP packet-outcome constraint costs and Bulk minimum-service tracking."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict


@dataclass
class ConstraintConfig:
    target_ctrl_miss: float = 0.90  # Calibrated feasible default (or strict 0.0 in stress tests)
    target_rt_miss: float = 0.25
    ref_ctrl_resolved: float = 50.0
    ref_rt_resolved: float = 20.0
    enable_bulk_starvation_cost: bool = True
    normalization: str = "fixed_reference"  # V2: per_resolved keeps cost advantages on a rate scale.


def compute_packet_costs(
    prev_obs: dict[str, Any],
    curr_obs: dict[str, Any],
    plan: dict[str, Any],
    dt: float,
    cfg: ConstraintConfig | None = None,
) -> Dict[str, float]:
    """Compute unique packet-outcome deadline violation counts and additive CMDP cost residuals.

    Each urgent packet is counted at most once via LEO6 counters:
      new_violations = delta_late + delta_deadline_dropped + delta_deadline_expired
      new_resolved   = delta_on_time + new_violations
    """
    cfg = cfg or ConstraintConfig()
    prev_ft = prev_obs.get("flow_telemetry", {})
    curr_ft = curr_obs.get("flow_telemetry", {})
    flows_by_id = {f["id"]: f for f in plan.get("flows", [])}

    ctrl_viol = 0
    ctrl_res = 0
    rt_viol = 0
    rt_res = 0
    bulk_shortfall = 0.0
    bulk_active_count = 0

    for fid, cf in curr_ft.items():
        pf = prev_ft.get(fid, {})
        cid = cf["class_id"]
        on_t = max(0, cf["on_time"] - pf.get("on_time", 0))
        late = max(0, cf["late"] - pf.get("late", 0))
        ddrp = max(0, cf["deadline_dropped"] - pf.get("deadline_dropped", 0))
        dexp = max(0, cf["deadline_expired"] - pf.get("deadline_expired", 0))
        viol = late + ddrp + dexp
        res = on_t + viol

        if cid == 0:
            ctrl_viol += viol
            ctrl_res += res
        elif cid == 1:
            rt_viol += viol
            rt_res += res
        elif cid == 2 and cfg.enable_bulk_starvation_cost:
            fmeta = flows_by_id.get(fid, {})
            min_bps = fmeta.get("min_goodput_bps") or 0.0
            if min_bps > 0.0 and dt > 0.0:
                was_active = pf.get("active", False) or cf.get("active", False)
                # Exempt completed TCP transfers
                tcp_complete = (
                    fmeta.get("protocol") == "tcp"
                    and cf["tcp_delivered_bytes"] >= fmeta.get("max_bytes", 0)
                )
                if was_active and not tcp_complete:
                    bulk_active_count += 1
                    d_udp = max(0, cf["udp_delivered_bytes"] - pf.get("udp_delivered_bytes", 0))
                    d_tcp = max(0, cf["tcp_delivered_bytes"] - pf.get("tcp_delivered_bytes", 0))
                    is_udp = cf.get("udp_generated", 0) > 0 or pf.get("udp_generated", 0) > 0
                    d_bytes = d_udp if is_udp else d_tcp
                    achieved_bps = (d_bytes * 8.0) / dt
                    if achieved_bps < min_bps:
                        bulk_shortfall += (min_bps - achieved_bps) / min_bps

    if cfg.normalization == "per_resolved":
        cost_ctrl_residual = ctrl_viol / ctrl_res - cfg.target_ctrl_miss if ctrl_res else 0.0
        cost_rt_residual = rt_viol / rt_res - cfg.target_rt_miss if rt_res else 0.0
    elif cfg.normalization == "fixed_reference":
        cost_ctrl_residual = (ctrl_viol - cfg.target_ctrl_miss * ctrl_res) / max(cfg.ref_ctrl_resolved, 1.0)
        cost_rt_residual = (rt_viol - cfg.target_rt_miss * rt_res) / max(cfg.ref_rt_resolved, 1.0)
    else:
        raise ValueError(f"Unknown CMDP normalization: {cfg.normalization}")
    cost_bulk = (bulk_shortfall / bulk_active_count) if bulk_active_count > 0 else 0.0

    return {
        "cost_control": float(cost_ctrl_residual),
        "cost_realtime": float(cost_rt_residual),
        "cost_bulk": float(cost_bulk),
        "ctrl_violations": float(ctrl_viol),
        "ctrl_resolved": float(ctrl_res),
        "rt_violations": float(rt_viol),
        "rt_resolved": float(rt_res),
    }

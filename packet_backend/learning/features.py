"""Variable-graph causal feature builder and 18-factor neuro-symbolic tree decoder."""
from __future__ import annotations

import heapq
import math
from typing import Any, Dict, Tuple
import numpy as np

from packet_backend.qos import CLASSES


NODE_FEAT_DIM = 12
EDGE_FEAT_DIM = 32
FLOW_FEAT_DIM = 10
COMPACT_FEAT_DIM = 32


class GraphFeatureBuilder:
    """Builds causal directed graph tensors and compact summary features without flattening."""

    def __init__(self, orbital_horizon_s: float = 0.5, *, preserve_legacy_udp_byte_feature: bool = False):
        self.orbital_horizon_s = float(max(orbital_horizon_s, 1e-3))
        self.preserve_legacy_udp_byte_feature = bool(preserve_legacy_udp_byte_feature)
        self.prev_time_s: float | None = None
        self.prev_queues: dict[tuple[int, int], dict] = {}
        self.prev_flow_telemetry: dict[int, dict] = {}
        self.prev_routes: dict[tuple[int, int, int], int] = {}
        self.prev_active_edge_ids: set[int] = set()
        self._cached_time_s: float | None = None
        self._cached_output: Dict[str, Any] | None = None

    def reset(self) -> None:
        self.prev_time_s = None
        self.prev_queues.clear()
        self.prev_flow_telemetry.clear()
        self.prev_routes.clear()
        self.prev_active_edge_ids.clear()
        self._cached_time_s = None
        self._cached_output = None

    def commit_routes(self, routes: dict[tuple[int, int, int], int]) -> None:
        self.prev_routes = dict(routes)

    def build(self, observation: dict, forecast_bundle: dict | None = None) -> Dict[str, Any]:
        now = float(observation["time_s"])
        if self._cached_time_s is not None and abs(now - self._cached_time_s) <= 1e-12 and self._cached_output is not None:
            return self._cached_output

        nodes = observation["nodes"]
        n_nodes = len(nodes)
        links = observation["links"]
        non_transit = set(observation.get("non_transit_nodes", []))
        queues = {(q["link_id"], q["direction"]): q for q in observation.get("queues", [])}
        qos = observation.get("qos") or {}
        weights = qos.get("weights", {"CONTROL": 4, "REALTIME": 2, "BULK": 1})
        total_weight = float(max(sum(weights.values()), 1))
        mtu_bytes = float(observation.get("mtu_bytes", 1500))

        dt = (now - self.prev_time_s) if (self.prev_time_s is not None and now > self.prev_time_s) else 0.0
        q_forecasts = (forecast_bundle or {}).get("queue_forecasts", {})
        o_forecasts = (forecast_bundle or {}).get("orbital_forecasts", {})
        use_q_fc = bool((forecast_bundle or {}).get("use_queue_forecast", False))
        use_o_fc = bool((forecast_bundle or {}).get("use_orbital_forecast", False))

        # Previous route edge usage counts per directed (u, v)
        edge_usage: dict[tuple[int, int], int] = {}
        total_route_entries = max(len(self.prev_routes), 1)
        for (_, src, _), nxt in self.prev_routes.items():
            edge_usage[(src, nxt)] = edge_usage.get((src, nxt), 0) + 1

        # Build directed edges
        E_dir = len(links) * 2
        edge_index = np.zeros((2, E_dir), dtype=np.int64)
        edge_attr = np.zeros((E_dir, EDGE_FEAT_DIM), dtype=np.float32)
        recent_loss_by_dir: dict[tuple[int, int], float] = {}

        in_deg = np.zeros(n_nodes, dtype=np.float32)
        out_deg = np.zeros(n_nodes, dtype=np.float32)
        agg_q_kb = np.zeros((n_nodes, 3), dtype=np.float32)
        cap_sum_mbps = np.zeros(n_nodes, dtype=np.float32)
        handover_flag = np.zeros(n_nodes, dtype=np.float32)

        curr_edge_ids = {e["id"] for e in links}
        if self.prev_active_edge_ids:
            changed_edges = (curr_edge_ids ^ self.prev_active_edge_ids)
            for e in links:
                if e["id"] in changed_edges:
                    handover_flag[e["a"]] = 1.0
                    handover_flag[e["b"]] = 1.0

        # Track global aggregates for compact vector
        q_utils_all = [[], [], []]
        pred_utils_all = [[], [], []]
        loss_rates_all = [[], [], []]
        orbital_lts = []
        ground_link_count = 0

        idx = 0
        for edge in links:
            eid = edge["id"]
            a, b = edge["a"], edge["b"]
            nom_d = float(edge["delay_s"])
            app_d = float(edge.get("applied_delay_s", nom_d))
            cap_bps = float(max(edge["capacity_bps"], 1.0))
            cap_Bps = cap_bps / 8.0
            q_pkts_lim = int(edge.get("queue_packets", 40))
            is_ground = 1.0 if (a in non_transit or b in non_transit) else 0.0
            if is_ground > 0.0:
                ground_link_count += 1

            o_fc = o_forecasts.get(eid, {})
            lt_low = o_fc.get("lifetime_lower_s")
            lt_up = o_fc.get("lifetime_upper_s")
            censored = 1.0 if o_fc.get("censored", True) else 0.0
            o_known = 1.0 if (use_o_fc and o_fc.get("source") == "orbital_model") else 0.0
            lt_low_norm = min(float(lt_low), self.orbital_horizon_s) / self.orbital_horizon_s if lt_low is not None else 1.0
            lt_up_norm = min(float(lt_up), self.orbital_horizon_s) / self.orbital_horizon_s if lt_up is not None else 1.0
            pred_d = float(o_fc.get("predicted_delay_s", nom_d)) if o_known else nom_d
            if o_known and lt_low is not None:
                orbital_lts.append(float(lt_low))

            for d, (u, v) in enumerate(((a, b), (b, a))):
                edge_index[0, idx] = u
                edge_index[1, idx] = v
                out_deg[u] += 1.0
                in_deg[v] += 1.0
                cap_sum_mbps[u] += cap_bps / 1e6

                q = queues.get((eid, d), {})
                prev_q = self.prev_queues.get((eid, d), {})
                q_fc = q_forecasts.get((eid, d), {}).get("classes", {})
                classes_q = q.get("classes", {})
                prev_classes_q = prev_q.get("classes", {})

                util_c, pkt_occ_c, arr_c, srv_c, rej_c, pred_u_c, ovf_c = [], [], [], [], [], [], []
                dir_loss_sum = 0.0
                for c_idx, cname in enumerate(CLASSES):
                    cq = classes_q.get(cname, {})
                    pq = prev_classes_q.get(cname, {})
                    slots = q_pkts_lim // 3 if c_idx < 2 else max(1, q_pkts_lim - 2 * (q_pkts_lim // 3))
                    buf_bytes = float(max(slots * (mtu_bytes + 2.0), 1.0))

                    c_bytes = float(cq.get("bytes", 0))
                    c_pkts = float(cq.get("packets", 0))
                    u_val = min(c_bytes / buf_bytes, 2.0)
                    p_val = min(c_pkts / max(slots, 1), 2.0)
                    util_c.append(u_val)
                    pkt_occ_c.append(p_val)
                    q_utils_all[c_idx].append(u_val)
                    agg_q_kb[u, c_idx] += c_bytes / 1000.0

                    if dt > 0.0 and pq:
                        d_arr = max(0.0, float(cq.get("arrived_bytes", 0)) - float(pq.get("arrived_bytes", 0)))
                        d_srv = max(0.0, float(cq.get("served_bytes", 0)) - float(pq.get("served_bytes", 0)))
                        d_rej = max(0.0, float(cq.get("rejected_bytes", 0)) - float(pq.get("rejected_bytes", 0)))
                        arr_rate = min((d_arr / dt) / cap_Bps, 2.0)
                        srv_rate = min((d_srv / dt) / cap_Bps, 2.0)
                        rej_rate = min((d_rej / dt) / cap_Bps, 2.0)
                        loss_frac = min(d_rej / max(d_arr, 1.0), 1.0) if d_arr > 0.0 else 0.0
                    else:
                        arr_rate = srv_rate = rej_rate = loss_frac = 0.0
                    arr_c.append(arr_rate)
                    srv_c.append(srv_rate)
                    rej_c.append(rej_rate)
                    loss_rates_all[c_idx].append(loss_frac)
                    dir_loss_sum += rej_rate

                    if use_q_fc and cname in q_fc:
                        p_bytes = float(q_fc[cname].get("predicted_bytes", c_bytes))
                        ovf = float(q_fc[cname].get("overflow_pressure_bytes", 0.0))
                        pu = min(p_bytes / buf_bytes, 2.0)
                        po = min(ovf / buf_bytes, 2.0)
                    else:
                        pu = u_val
                        po = 0.0
                    pred_u_c.append(pu)
                    ovf_c.append(po)
                    pred_utils_all[c_idx].append(pu)

                recent_loss_by_dir[(eid, d)] = dir_loss_sum / 3.0
                sw_frac = min(edge_usage.get((u, v), 0) / total_route_entries, 1.0)

                edge_attr[idx] = np.array([
                    nom_d / 0.1,
                    app_d / 0.1,
                    cap_bps / 1e8,
                    is_ground,
                    1.0,  # active
                    *util_c,
                    *pkt_occ_c,
                    *arr_c,
                    *srv_c,
                    *rej_c,
                    *pred_u_c,
                    *ovf_c,
                    lt_low_norm,
                    lt_up_norm,
                    censored,
                    o_known,
                    pred_d / 0.1,
                    sw_frac,
                ], dtype=np.float32)
                idx += 1

        # Flow features
        active_flows = observation.get("active_flows", [])
        F_cnt = len(active_flows)
        flow_index = np.zeros((2, F_cnt), dtype=np.int64)
        flow_attr = np.zeros((F_cnt, FLOW_FEAT_DIM), dtype=np.float32)
        flow_telemetry = observation.get("flow_telemetry", {})
        local_demand = np.zeros((n_nodes, 3), dtype=np.float32)

        class_counts = [0.0, 0.0, 0.0]
        miss_rates = [[], [], []]
        for fi, fl in enumerate(active_flows):
            fid = fl["id"]
            src, dst = fl["src"], fl["dst"]
            cid = int(fl["class_id"])
            flow_index[0, fi] = src
            flow_index[1, fi] = dst
            class_counts[cid] += 1.0
            local_demand[src, cid] += 1.0

            dl = fl.get("deadline_s")
            has_dl = 1.0 if dl is not None else 0.0
            dl_norm = float(dl) / 0.1 if dl is not None else 0.0
            is_tcp = 1.0 if fl.get("protocol") == "tcp" else 0.0
            sz_norm = float(fl.get("size", 1000)) / 1500.0

            cft = flow_telemetry.get(fid, {})
            pft = self.prev_flow_telemetry.get(fid, {})
            if dt > 0.0 and cft and pft:
                d_gen = max(0, cft["udp_generated"] - pft.get("udp_generated", 0))
                # `tcp_delivered_bytes` mirrors the generic receive-byte
                # counter for UDP flows; choose the protocol's unique payload
                # counter so the Compact state does not double-count delivery.
                if fl.get("protocol") == "udp":
                    d_del_b = max(0, cft["udp_delivered_bytes"] - pft.get("udp_delivered_bytes", 0))
                    if self.preserve_legacy_udp_byte_feature:
                        d_del_b += max(0, cft["tcp_delivered_bytes"] - pft.get("tcp_delivered_bytes", 0))
                else:
                    d_del_b = max(0, cft["tcp_delivered_bytes"] - pft.get("tcp_delivered_bytes", 0))
                offered_mbps = (d_gen * float(fl.get("size", 1000)) * 8.0 / dt) / 1e6
                deliv_mbps = (d_del_b * 8.0 / dt) / 1e6
                d_ont = max(0, cft["on_time"] - pft.get("on_time", 0))
                d_viol = (
                    max(0, cft["late"] - pft.get("late", 0))
                    + max(0, cft["deadline_dropped"] - pft.get("deadline_dropped", 0))
                    + max(0, cft["deadline_expired"] - pft.get("deadline_expired", 0))
                )
                m_ratio = d_viol / max(d_ont + d_viol, 1) if (d_ont + d_viol) > 0 else 0.0
            else:
                offered_mbps = deliv_mbps = m_ratio = 0.0
            miss_rates[cid].append(m_ratio)

            one_hot = [1.0 if cid == j else 0.0 for j in range(3)]
            flow_attr[fi] = np.array([
                *one_hot,
                sz_norm,
                dl_norm,
                has_dl,
                is_tcp,
                min(offered_mbps / 10.0, 2.0),
                min(deliv_mbps / 10.0, 2.0),
                m_ratio,
            ], dtype=np.float32)

        # Node features
        node_x = np.zeros((n_nodes, NODE_FEAT_DIM), dtype=np.float32)
        for i in range(n_nodes):
            node_x[i] = np.array([
                1.0 if i in non_transit else 0.0,
                in_deg[i] / 10.0,
                out_deg[i] / 10.0,
                min(agg_q_kb[i, 0] / 50.0, 2.0),
                min(agg_q_kb[i, 1] / 50.0, 2.0),
                min(agg_q_kb[i, 2] / 50.0, 2.0),
                min(local_demand[i, 0] / 5.0, 2.0),
                min(local_demand[i, 1] / 5.0, 2.0),
                min(local_demand[i, 2] / 5.0, 2.0),
                min((cap_sum_mbps[i] / max(out_deg[i], 1.0)) / 100.0, 2.0),
                handover_flag[i],
                1.0 if (in_deg[i] > 0 or out_deg[i] > 0) else 0.0,
            ], dtype=np.float32)

        # Compact 32-dim global causal summary vector
        def _mean(xs):
            return float(np.mean(xs)) if xs else 0.0

        def _max(xs):
            return float(np.max(xs)) if xs else 0.0

        compact = np.array([
            _mean(q_utils_all[0]), _mean(q_utils_all[1]), _mean(q_utils_all[2]),
            _max(q_utils_all[0]), _max(q_utils_all[1]), _max(q_utils_all[2]),
            _mean(pred_utils_all[0]), _mean(pred_utils_all[1]), _mean(pred_utils_all[2]),
            _max(pred_utils_all[0]), _max(pred_utils_all[1]), _max(pred_utils_all[2]),
            _mean(loss_rates_all[0]), _mean(loss_rates_all[1]), _mean(loss_rates_all[2]),
            _max(loss_rates_all[0]), _max(loss_rates_all[1]), _max(loss_rates_all[2]),
            class_counts[0] / 5.0, class_counts[1] / 5.0, class_counts[2] / 5.0,
            _mean(miss_rates[0]), _mean(miss_rates[1]), _mean(miss_rates[2]),
            min(orbital_lts) / self.orbital_horizon_s if orbital_lts else 1.0,
            _mean(orbital_lts) / self.orbital_horizon_s if orbital_lts else 1.0,
            float(len(links)) / 500.0,
            float(ground_link_count) / 20.0,
            float(np.sum(handover_flag) > 0),
            weights["CONTROL"] / total_weight,
            weights["REALTIME"] / total_weight,
            weights["BULK"] / total_weight,
        ], dtype=np.float32)

        # Update causal state for next timestamp
        self.prev_time_s = now
        self.prev_queues = {k: dict(v) for k, v in queues.items()}
        self.prev_flow_telemetry = {k: dict(v) for k, v in flow_telemetry.items()}
        self.prev_active_edge_ids = curr_edge_ids

        out = {
            "node_x": node_x,
            "edge_index": edge_index,
            "edge_attr": edge_attr,
            "flow_index": flow_index,
            "flow_attr": flow_attr,
            "compact_vec": compact,
            "recent_loss_by_dir": recent_loss_by_dir,
        }
        self._cached_time_s = now
        self._cached_output = out
        return out


# Bounds & calibrated heuristic baselines for 6 factors per class:
# (prop_w, curr_q_w, pred_q_w, orbital_risk_s, recent_loss_s, switch_s)
FACTOR_BOUNDS = np.array([
    [0.5, 2.0],   # prop_weight (around 1.0)
    [0.0, 5.0],   # curr_queue_weight
    [0.0, 5.0],   # pred_queue_weight
    [0.0, 0.25],  # orbital_risk_weight (seconds)
    [0.0, 0.50],  # recent_loss_weight (seconds)
    [0.0, 0.05],  # switch_weight (seconds)
], dtype=np.float32)

DEFAULT_FACTOR_BASELINES = np.array([
    [1.0, 1.0, 0.5, 0.03, 0.05, 0.005],  # CONTROL
    [1.0, 1.0, 0.5, 0.03, 0.05, 0.005],  # REALTIME
    [1.0, 1.0, 0.5, 0.03, 0.05, 0.005],  # BULK
], dtype=np.float32)


def map_latent_to_factors(
    u_tanh: np.ndarray,
    baselines: np.ndarray = DEFAULT_FACTOR_BASELINES,
    bounds: np.ndarray = FACTOR_BOUNDS,
) -> np.ndarray:
    """Map u = tanh(z) in (-1, 1)^{18} to bounded (3, 6) factors, exact baseline at u=0."""
    u = np.asarray(u_tanh, dtype=np.float32).reshape(3, 6)
    low = bounds[:, 0][None, :]
    high = bounds[:, 1][None, :]
    factors = baselines + np.where(u >= 0.0, u * (high - baselines), u * (baselines - low))
    return np.clip(factors, low, high)


class NeuroSymbolicFactorDecoder:
    """Decodes 18 class-specific routing factors into loop-free per-(class, dst) trees."""

    def __init__(
        self,
        orbital_horizon_s: float = 0.5,
        baselines: np.ndarray | None = None,
    ):
        self.orbital_horizon_s = float(max(orbital_horizon_s, 1e-3))
        self.baselines = DEFAULT_FACTOR_BASELINES.copy() if baselines is None else np.asarray(baselines, dtype=np.float32).reshape(3, 6)
        self.previous_routes: dict[tuple[int, int, int], int] = {}

    def reset(self) -> None:
        self.previous_routes.clear()

    def decode(
        self,
        observation: dict,
        factors: np.ndarray,
        forecast_bundle: dict | None = None,
        recent_loss_by_dir: dict[tuple[int, int], float] | None = None,
    ) -> dict[tuple[int, int, int], int]:
        factors = np.asarray(factors, dtype=np.float32).reshape(3, 6)
        nodes = observation["nodes"]
        links = observation["links"]
        non_transit = set(observation.get("non_transit_nodes", []))
        queues = {(q["link_id"], q["direction"]): q for q in observation.get("queues", [])}
        weights = (observation.get("qos") or {}).get("weights", {"CONTROL": 4, "REALTIME": 2, "BULK": 1})
        total_weight = float(max(sum(weights.values()), 1))

        q_forecasts = (forecast_bundle or {}).get("queue_forecasts", {})
        o_forecasts = (forecast_bundle or {}).get("orbital_forecasts", {})
        use_q_fc = bool((forecast_bundle or {}).get("use_queue_forecast", False))
        use_o_fc = bool((forecast_bundle or {}).get("use_orbital_forecast", False))
        loss_map = recent_loss_by_dir or {}

        # Snapshot previous routes immutably for the entire decode call
        prev_snapshot = dict(self.previous_routes)
        routes_out: dict[tuple[int, int, int], int] = {}

        for c, cname in enumerate(CLASSES):
            prop_w, cq_w, pq_w, orb_w, loss_w, sw_w = [float(x) for x in factors[c]]
            w_class = weights[cname] / total_weight

            for dst in observation["destinations"]:
                reverse = [[] for _ in nodes]
                for edge in links:
                    eid = edge["id"]
                    prop_delay = float(edge["delay_s"])
                    cap = float(max(edge["capacity_bps"], 1.0))
                    service_rate_bps = cap * w_class

                    # Bounded orbital risk (never creates false disconnections)
                    orb_risk = 0.0
                    if use_o_fc and eid in o_forecasts:
                        fc = o_forecasts[eid]
                        if not fc.get("censored", True):
                            lt = fc.get("lifetime_lower_s")
                            if lt is not None:
                                risk_frac = max(0.0, 1.0 - float(lt) / self.orbital_horizon_s)
                                orb_risk = orb_w * risk_frac

                    for direction, (u, v) in enumerate(((edge["a"], edge["b"]), (edge["b"], edge["a"]))):
                        q_entry = queues.get((eid, direction), {})
                        c_bytes = float(q_entry.get("classes", {}).get(cname, {}).get("bytes", 0))
                        curr_q_delay = (c_bytes * 8.0) / max(service_rate_bps, 1.0)

                        pred_q_delay = 0.0
                        if use_q_fc and (eid, direction) in q_forecasts:
                            p_bytes = float(q_forecasts[(eid, direction)]["classes"][cname].get("predicted_bytes", c_bytes))
                            pred_q_delay = (p_bytes * 8.0) / max(service_rate_bps, 1.0)

                        loss_pen = loss_w * float(loss_map.get((eid, direction), 0.0))

                        old_hop = prev_snapshot.get((c, u, dst))
                        sw_pen = sw_w if (old_hop is not None and old_hop != v) else 0.0

                        cost = (
                            prop_w * prop_delay
                            + cq_w * curr_q_delay
                            + pq_w * pred_q_delay
                            + orb_risk
                            + loss_pen
                            + sw_pen
                        )
                        reverse[v].append((u, max(cost, 1e-6)))

                distances = {dst: 0.0}
                pending = [(0.0, dst)]
                class_dst_routes = {}

                while pending:
                    dist, node = heapq.heappop(pending)
                    if dist != distances[node]:
                        continue
                    if node != dst and node in non_transit:
                        continue
                    for neighbor, weight in sorted(reverse[node]):
                        candidate = dist + weight
                        if candidate < distances.get(neighbor, math.inf):
                            distances[neighbor] = candidate
                            class_dst_routes[neighbor] = node
                            heapq.heappush(pending, (candidate, neighbor))

                for src, nxt in class_dst_routes.items():
                    routes_out[c, src, dst] = nxt

        self.previous_routes = dict(routes_out)
        return routes_out

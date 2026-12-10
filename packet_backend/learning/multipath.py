"""Loop-free path tools and the shared AM-DDQN multipath decoder."""
from __future__ import annotations
import heapq
import math
import numpy as np

class LoopFreePathTools:
    @staticmethod
    def _path(obs, src, dst, excluded_link=None, *, cls=1, access_scale=1.0, demand_bps=0.0):
        ground = set(obs.get("non_transit_nodes", []))
        adj = [[] for _ in obs["nodes"]]
        queues = {(q["link_id"], q["direction"]): q for q in obs["queues"]}
        names = ("CONTROL", "REALTIME", "BULK")
        qos_weights = obs.get("qos", {}).get("weights", {"CONTROL": 4, "REALTIME": 2, "BULK": 1})
        for edge in obs["links"]:
            if edge["id"] == excluded_link:
                continue
            cap = max(float(edge["capacity_bps"]), 1.0)
            for direction, (a, b) in enumerate(((edge["a"], edge["b"]), (edge["b"], edge["a"]))):
                if b in ground and b != dst:
                    continue
                row = queues.get((edge["id"], direction), {})
                class_rows = row.get("classes", {})
                own = float(class_rows.get(names[cls], {}).get("bytes", 0))
                higher = sum(float(class_rows.get(names[i], {}).get("bytes", 0)) for i in range(cls))
                active_weight = sum(float(qos_weights[names[i]]) for i in range(3)
                                    if float(class_rows.get(names[i], {}).get("packets", 0)) > 0 or i == cls)
                service = cap if cls == 0 and obs.get("qos", {}).get("scheduler") in ("hybrid_edf_drr", "packet_edf_drr") \
                    else cap*float(qos_weights[names[cls]])/max(active_weight, 1.0)
                queue_delay = (own + higher)*8/max(service, 1.0)
                ground_scale = access_scale if a in ground or b in ground else 1.0
                capacity_pressure = max(0.0, demand_bps/cap-.65)*.004
                cost = (float(edge.get("applied_delay_s", edge["delay_s"]))
                        + queue_delay*ground_scale + capacity_pressure)
                adj[a].append((b, cost, edge["id"]))
        dist, parent = {src: 0.0}, {}
        todo = [(0.0, src)]
        while todo:
            d, u = heapq.heappop(todo)
            if d != dist[u]:
                continue
            if u == dst:
                break
            for v, w, edge_id in sorted(adj[u]):
                nd = d+w
                if nd < dist.get(v, math.inf):
                    dist[v], parent[v] = nd, (u, edge_id)
                    heapq.heappush(todo, (nd, v))
        if dst not in dist:
            return None
        path, edges, cur = [dst], [], dst
        while cur != src:
            prev, edge_id = parent[cur]
            edges.append(edge_id)
            path.append(prev)
            cur = prev
        return list(reversed(path)), list(reversed(edges)), dist[dst]

    @staticmethod
    def _tree_path(routes, cls, src, dst):
        path, seen, node = [src], set(), src
        while node != dst:
            if node in seen or (cls, node, dst) not in routes:
                return None
            seen.add(node)
            node = routes[cls, node, dst]
            path.append(node)
        return path


class AMDDNNPathDecoder:
    """Keep QoS Current routes and alter only each Realtime flow's path split."""

    def __init__(self, max_alternate_share: float = 0.75, *,
                 alternate_bottleneck: str = "access"):
        
        self.path_helper = LoopFreePathTools()
        self.max_alternate_share = float(np.clip(max_alternate_share, 0.0, 1.0))
        if alternate_bottleneck not in ("access", "pressure"):
            raise ValueError("alternate_bottleneck must be 'access' or 'pressure'")
        self.alternate_bottleneck = alternate_bottleneck
        self.base_policy = None
        self.flow_splits: dict[int, float] | None = None
        self.scheduler_weights = None
        self.last_diagnostics: dict = {}

    def reset(self):
        self.flow_splits = None
        self.last_diagnostics = {}
        if self.base_policy is not None:
            self.base_policy.reset()

    def candidate_paths(self, obs: dict, routes: dict, flow: dict):
        """Return the exact QoS Current primary and loop-free alternate paths used by splitting."""
        from packet_backend.predictive import tree

        fid, src, dst = int(flow["id"]), int(flow["src"]), int(flow["dst"])
        primary = self.path_helper._tree_path(routes, 1, src, dst)
        if not primary or len(primary) < 2:
            return None, None, None, None
        links_by_pair = {frozenset((int(e["a"]), int(e["b"]))): e for e in obs["links"]}
        primary_edges = [links_by_pair[frozenset((u, v))]["id"]
                         for u, v in zip(primary[:-1], primary[1:])]
        edges_by_id = {int(e["id"]): e for e in obs["links"]}
        queues = {(int(q["link_id"]), int(q["direction"])): q for q in obs["queues"]}

        def pressure(edge_id):
            edge = edges_by_id[edge_id]
            delay = float(edge.get("applied_delay_s", edge["delay_s"]))
            capacity = max(float(edge["capacity_bps"]), 1.0)
            direction = 0 if (int(edge["a"]), int(edge["b"])) in set(zip(primary[:-1], primary[1:])) else 1
            row = queues.get((edge_id, direction), {})
            classes = row.get("classes", {})
            competing = float(classes.get("CONTROL", {}).get("bytes", 0))
            realtime = float(classes.get("REALTIME", {}).get("bytes", 0))
            return delay + 8.0*(competing+realtime)/capacity

        ground = set(int(n) for n in obs.get("non_transit_nodes", []))
        if self.alternate_bottleneck == "pressure":
            # Experimental path candidate: divert around the currently most
            # congested primary edge, even when that edge is not the terminal
            # ground-access edge. Default behavior remains the V2 access mode.
            bottleneck = max(primary_edges, key=pressure)
        else:
            bottleneck = (primary_edges[0] if src in ground else
                          primary_edges[-1] if dst in ground else
                          max(primary_edges, key=pressure))
        alt = self.path_helper._path(obs, src, dst, bottleneck, cls=1)
        if alt is None or alt[0] == primary:
            return primary, None, bottleneck, None

        def alt_cost(edge, direction, _u, _v):
            if int(edge["id"]) == bottleneck:
                return None
            capacity = max(float(edge["capacity_bps"]), 1.0)
            row = queues.get((int(edge["id"]), int(direction)), {})
            queued = float(row.get("bytes", 0))
            return float(edge.get("applied_delay_s", edge["delay_s"])) + 8.0*queued/capacity

        alt_tree = tree(obs["nodes"], dst, obs["links"], alt_cost,
                        obs.get("non_transit_nodes", ()))
        alt_routes = {(1, node, destination): nxt for (node, destination), nxt in alt_tree.items()
                      if destination == dst}
        alt_path = self.path_helper._tree_path(alt_routes, 1, src, dst)
        if not alt_path or alt_path == primary:
            return primary, None, bottleneck, None
        return primary, alt_path, bottleneck, alt_tree

    def decode(self, obs: dict, action) -> dict:
        from packet_backend.predictive import PredictivePolicy, tree
        from packet_backend.prediction import settings

        raw = np.asarray(action, dtype=np.float32).reshape(-1)
        if raw.size != 1:
            raise ValueError("Realtime residual policy takes exactly one action")
        alternate_share = float(np.clip(raw[0], 0.0, self.max_alternate_share))
        if self.base_policy is None:
            self.base_policy = PredictivePolicy("qos_current", settings(obs.get("prediction", {})))
        routes = self.base_policy(obs)
        if alternate_share <= 0.0:
            # Exact baseline path: no per-flow table and no SPLITS command.
            self.flow_splits = None
            self.last_diagnostics = {
                "latent_action": float(raw[0]),
                "applied_realtime_alternate_share": 0.0,
                "realtime_primary_share": 1.0,
                "realtime_flow_primary_shares": {},
                "realtime_flow_alternate_paths": {},
                "scheduler_update_command_sent": False,
            }
            return routes
        self.flow_splits = {}
        active = [f for f in obs.get("active_flows", [])
                  if f.get("protocol") == "udp" and int(f.get("class_id", -1)) == 1]
        alternate_paths = {}
        for flow in active:
            fid, src, dst = int(flow["id"]), int(flow["src"]), int(flow["dst"])
            primary, alt_path, bottleneck, alt_tree = self.candidate_paths(obs, routes, flow)
            if primary is None:
                continue
            if alt_tree is None:
                self.flow_splits[fid] = 1.0
                continue
            alternate_paths[str(fid)] = list(alt_path)

            p0_share = 1.0-alternate_share
            self.flow_splits[fid] = p0_share
            primary_code, alternate_code = 3+2*fid, 4+2*fid
            for (cls, node, destination), nxt in list(routes.items()):
                if cls == 1 and destination == dst:
                    routes[primary_code, node, destination] = nxt

            for (node, destination), nxt in alt_tree.items():
                if destination == dst:
                    routes[alternate_code, node, destination] = nxt

        # Deliberately no SCHEDULER command: scheduler_weights remains None, so
        # EngineSession preserves the scenario's original hybrid EDF-DRR mode.
        self.last_diagnostics = {
            "latent_action": float(raw[0]),
            "applied_realtime_alternate_share": alternate_share,
            "realtime_primary_share": 1.0-alternate_share,
            "realtime_flow_primary_shares": dict(self.flow_splits),
            "realtime_flow_alternate_paths": alternate_paths,
            "scheduler_update_command_sent": False,
        }
        return routes



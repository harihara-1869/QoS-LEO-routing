"""Optimistic physical deadline ceilings for the training and validation stress workloads.

The graph relaxation combines links available during each packet window and uses
their minimum propagation delays. A fractional access-cut LP also limits bytes
that can be serialized over time at every source and destination ground station.
"""
import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import heapq
from math import ceil, floor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csr_matrix, vstack

from experiments.benchmark_symbolic_v2 import scenarios
from experiments.final_study import write_json
from packet_backend.learning.deadline_decoder import UDP_WIRE_OVERHEAD
from packet_backend.scenario import prepare

SLOT = .010
EPS = 1e-8


def distances(adjacency, root, ground):
    costs = {root: 0.0}
    pending = [(0.0, root)]
    while pending:
        cost, node = heapq.heappop(pending)
        if cost != costs[node] or (node in ground and node != root):
            continue
        for nxt, prop, serialization in adjacency[node]:
            value = cost + prop + serialization
            if value < costs.get(nxt, float("inf")):
                costs[nxt] = value
                heapq.heappush(pending, (value, nxt))
    return costs


def relaxed_cohorts(plan):
    ground = {plan["nodes"].index(g[0]) for g in plan["source_scenario"]["ground_stations"]}
    if plan["allow_ground_transit"]:
        raise ValueError("The stress workload bound expects terminal-only ground stations")
    snapshots, links = plan["snapshots"], plan["links"]
    times = [s["time_s"] for s in snapshots] + [plan["duration_s"]]
    cut = defaultdict(float)
    for index, snapshot in enumerate(snapshots):
        start, end = times[index:index+2]
        for link in snapshot["links"]:
            meta = links[link["id"]]
            terminals = ground.intersection((meta["a"], meta["b"]))
            for terminal in terminals:
                for tick in range(floor(start/SLOT),ceil(end/SLOT)):
                    dt = max(0, min(end,(tick+1)*SLOT)-max(start,tick*SLOT))
                    cut[terminal,tick] += dt*meta["capacity_bps"]/8000
    # One independent transmitter in each direction of every point-to-point link.
    capacities = {(terminal,direction,tick): value for (terminal,tick),value in cut.items()
                  for direction in ("out","in")}
    cohorts, generated, impossible = Counter(), Counter(), Counter()
    graph_cache = {}
    for flow in plan["flows"]:
        cls = flow["class_id"]
        if cls >= 2:
            continue
        if flow["protocol"] != "udp" or flow["rate"] <= 0:
            raise ValueError("The stress workload bound expects offered urgent UDP")
        src, dst = flow["src"], flow["dst"]
        wire = flow["size"] + UDP_WIRE_OVERHEAD
        interval = flow["size"]*8/flow["rate"]
        horizon = min(flow["end"],plan["duration_s"])
        for number in range(ceil((horizon-flow["start"])/interval)):
            release = flow["start"] + number*interval
            if release >= horizon:
                break
            generated[cls] += 1
            deadline = min(release+flow["deadline_s"],plan["duration_s"])
            lo = max(0,bisect_right(times,release-EPS)-1)
            hi = min(len(snapshots),bisect_left(times,deadline+EPS))
            key = src,dst,wire,lo,hi
            if key not in graph_cache:
                minimum = {}
                for snap in snapshots[lo:hi]:
                    for edge in snap["links"]:
                        lid = edge["id"]
                        minimum[lid] = min(minimum.get(lid,float("inf")),edge["delay_s"])
                adjacency = defaultdict(list)
                for lid,prop in minimum.items():
                    link = links[lid]
                    a,b = link["a"],link["b"]
                    tx = wire*8/link["capacity_bps"]
                    adjacency[a].append((b,prop,tx))
                    adjacency[b].append((a,prop,tx))
                from_source = distances(adjacency,src,ground)
                to_destination = distances(adjacency,dst,ground)
                tail = min((prop+to_destination.get(node,float("inf")) for node,prop,_ in adjacency[src]), default=float("inf"))
                head = min((from_source.get(node,float("inf")) for node,_,_ in adjacency[dst]), default=float("inf"))
                graph_cache[key] = from_source.get(dst,float("inf")), tail, head
            optimistic, tail, head = graph_cache[key]
            if optimistic > deadline-release+EPS:
                impossible[cls] += 1
                continue
            start = floor((release-EPS)/SLOT)
            latest_source = ceil((deadline-tail+EPS)/SLOT)
            earliest_dest = floor((release+head-EPS)/SLOT)
            stop = ceil((deadline+EPS)/SLOT)
            windows = tuple((node,direction,a,b) for node,direction,a,b in
                            ((src,"out",start,latest_source),(dst,"in",earliest_dest,stop)) if node in ground)
            cohorts[cls,wire,windows] += 1
    return cohorts, generated, impossible, capacities


def solve_bound(plan):
    cohorts, offered, impossible, capacities = relaxed_cohorts(plan)
    bounds, eq, ub, inequalities = [], [], [], []
    eq_coords, ub_coords = [], []
    cap_rows = {}
    admitted = defaultdict(list)
    for (cls,wire,windows), count in cohorts.items():
        x = len(bounds)
        bounds.append((0,count))
        admitted[cls].append(x)
        for terminal,direction,a,b in windows:
            eq_row = len(eq)
            eq.append(0)
            eq_coords.append((eq_row,x,-1))
            for tick in range(a,b):
                port = (terminal,direction,tick)
                budget = capacities.get(port,0)
                if not budget:
                    continue
                if port not in cap_rows:
                    cap_rows[port] = len(ub)
                    ub.append(budget)
                y = len(bounds)
                bounds.append((0,None))
                eq_coords.append((eq_row,y,1))
                ub_coords.append((cap_rows[port],y,wire/1000))
    joint = len(bounds)
    bounds.append((0,1))
    for cls, count in offered.items():
        ix = len(ub)
        ub.append(0)
        ub_coords.extend((ix,x,-1) for x in admitted[cls])
        ub_coords.append((ix,joint,count))
    def sparse(coords,n_rows):
        if not coords:
            return None
        i,j,values=zip(*coords)
        return coo_matrix((values,(i,j)),shape=(n_rows,len(bounds))).tocsr()
    matrix_eq = sparse(eq_coords,len(eq))
    matrix_ub = sparse(ub_coords,len(ub))
    def maximize(variable_ids, min_control=None):
        objective = np.zeros(len(bounds))
        objective[variable_ids] = -1
        limits, allowances = matrix_ub, ub
        if min_control is not None:
            x = admitted[0]
            requirement = csr_matrix(([-1]*len(x), ([0]*len(x),x)), shape=(1,len(bounds)))
            limits = vstack((limits, requirement), format="csr")
            allowances = [*ub, -ceil(offered[0]*min_control)]
        result = linprog(objective,A_eq=matrix_eq,b_eq=eq,A_ub=limits,b_ub=allowances,
                         bounds=bounds,method="highs")
        if result.status == 2 and min_control is not None:
            return None
        if not result.success:
            raise RuntimeError(result.message)
        return -float(result.fun)
    class_ceilings = {}
    for cls, name in ((0,"control"),(1,"realtime")):
        best = maximize(admitted[cls])
        class_ceilings[name] = {"generated":offered[cls], "individually_impossible":impossible[cls],
                              "fractional_cut_upper_count":best,
                              "integer_upper_count":floor(best+1e-5),
                              "integer_upper_rate":floor(best+1e-5)/offered[cls]}
    conditional = maximize(admitted[1], min_control=.98)
    return {"classes":class_ceilings,"simultaneous_common_rate_upper":maximize([joint]),
            "realtime_upper_if_control_at_least_98pct":None if conditional is None else floor(conditional+1e-5)/offered[1]}


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path("runs/symbolic_v2/physical_bounds.json"))
    args=parser.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    report=[]
    for split,entry,scenario in scenarios():
        if entry["family"] not in ("burst","overload"):
            continue
        with TemporaryDirectory(prefix="deadline-bounds-") as temp:
            plan=prepare(scenario,Path(temp),class_routing=True,telemetry_v2=True)
            result=solve_bound(plan)
        result.update(split=split, id=entry["id"], family=entry["family"], seed=entry["seed"])
        print(result,flush=True)
        report.append(result)
    write_json(args.output,report)

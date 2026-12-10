"""Attribute V1 late Realtime packet delay using saved ns-3 transmit and delivery events."""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import csv
from pathlib import Path
from statistics import mean
from itertools import islice
import heapq

from experiments.final_study import read_json, write_json
from packet_backend.results import percentile


def summarize_values(values):
    return {"mean": mean(values), "median": percentile(values, .5), "p95": percentile(values, .95)}


def shortest(plan, active, source, destination, wire, non_transit):
    adjacent = [[] for _ in plan["nodes"]]
    for link_id, delay in active.items():
        edge = plan["links"][link_id]
        a, b = edge["a"], edge["b"]
        cost = delay + wire * 8 / edge["capacity_bps"]
        adjacent[a].append((b, cost))
        adjacent[b].append((a, cost))
    distance = {source: 0.0}
    pending = [(0.0, source)]
    while pending:
        length, node = heapq.heappop(pending)
        if node == destination:
            return length
        if length != distance[node] or (node in non_transit and node != source):
            continue
        for nxt, cost in adjacent[node]:
            new = length + cost
            if new < distance.get(nxt, float("inf")):
                distance[nxt] = new
                heapq.heappush(pending, (new, nxt))
    return None


def attribute(directory):
    plan = read_json(directory / "prepared.json")
    config = plan["source_scenario"]
    assert not any(config.get("links", {}).get(key, 0) for key in
                   ("ground_jitter_median_s", "ground_uplink_loss_rate", "ground_downlink_loss_rate"))
    ground = {plan["nodes"].index(station[0]) for station in config["ground_stations"]}
    link_names = {edge["id"]: (plan["nodes"][edge["a"]], plan["nodes"][edge["b"]]) for edge in plan["links"]}
    ground_links = {e["id"] for e in plan["links"] if e["a"] in ground or e["b"] in ground}
    directed = {(a,b): (e["id"], d) for e in plan["links"]
                for d, (a,b) in enumerate(((e["a"],e["b"]), (e["b"],e["a"])))}
    ticks = [s["time_s"] for s in plan["snapshots"]]
    active = [{e["id"]:e["delay_s"] for e in s["links"]} for s in plan["snapshots"]]
    by_uid, by_link, route_events = defaultdict(list), defaultdict(list), defaultdict(list)
    with (directory/"events.tsv").open() as stream:
        for event in csv.DictReader(stream, delimiter="\t"):
            kind = event["kind"]
            if kind == "tx":
                lid, direction, uid = (int(event[k]) for k in ("item","a","b"))
                now = float(event["time_s"])
                wire = int(float(event["value"]))
                elapsed = wire*8 / plan["links"][lid]["capacity_bps"]
                prop = active[bisect_right(ticks,now+1e-10)-1][lid]
                tx = {"time": now, "tx_end": now+elapsed, "arrival":now+elapsed+prop,
                      "serialization":elapsed,"propagation":prop,"link":lid,"direction":direction,"wire":wire}
                by_uid[uid].append(tx)
                by_link[lid,direction].append((uid, tx))
            elif kind == "class_route" and event["detail"] == "1":
                route_events[int(event["item"]),int(event["a"])].append((float(event["time_s"]),int(event["b"])))
            elif kind == "class_service":
                tx["class"] = int(event["b"])
    ends = {k: [tx["tx_end"] for _,tx in records] for k,records in by_link.items()}
    arrivals = defaultdict(lambda: defaultdict(list))
    for key, records in by_link.items():
        for uid, record in records:
            arrivals[key][round(record["arrival"]*1e9)].append(uid)
    flow_by_id = {f["id"]: f for f in plan["flows"]}
    shortest_cache = {}
    metrics=[]
    misses = []
    hotspots = defaultdict(Counter)
    with (directory/"udp.tsv").open() as stream:
        for packet in csv.DictReader(stream, delimiter="\t"):
            flow = flow_by_id[int(packet["flow_id"])]
            start, end = float(packet["created_s"]), float(packet["ended_s"])
            if flow["class_id"] != 1 or packet["status"] != "delivered" or end-start <= flow["deadline_s"]+1e-9:
                continue
            hops = list(map(int, packet["path"].split(",")))
            links = [directed[a,b] for a,b in zip(hops,hops[1:])]
            finish = round(end*1e9)
            matching = []
            for offset in range(-3,4):
                for uid in arrivals[links[-1]].get(finish+offset,[]):
                    records = by_uid[uid]
                    if [(r["link"],r["direction"]) for r in records] == links and all(r["class"] == 1 for r in records):
                        matching.append(records)
            if len(matching) != 1:
                misses.append(int(packet["packet_id"]))
                continue
            measurements = Counter()
            ready = start
            changed_since_send = False
            disagrees_with_forwarding_table = False
            for (node, nxt), record in zip(zip(hops,hops[1:]),matching[0]):
                changes = route_events[node,flow["dst"]]
                at_send = bisect_right(changes,(start,65535))-1
                at_enqueue = bisect_right(changes,(ready+1e-9,65535))-1
                changed_since_send |= at_send < 0 or changes[at_send][1] != nxt
                disagrees_with_forwarding_table |= at_enqueue < 0 or changes[at_enqueue][1] != nxt
                link = record["link"],record["direction"]
                kind = "ground" if link[0] in ground_links else "isl"
                sent = record["time"]
                wait = max(0, sent-ready)
                measurements[kind+"_queue"] += wait
                if kind == "ground":
                    endpoint = "uplink" if node in ground else "downlink"
                    measurements[endpoint+"_queue"] += wait
                measurements[kind+"_propagation"] += record["propagation"]
                measurements[kind+"_serialization"] += record["serialization"]
                for _, competing in islice(by_link[link], bisect_right(ends[link], ready+1e-10), None):
                    if competing["time"] >= sent-1e-10:
                        break
                    overlap = max(0, min(sent,competing["tx_end"])-max(ready,competing["time"]))
                    label = CLASSES[competing["class"]]
                    measurements[kind+"_waiting_for_"+label] += overlap
                    hotspots[link]["waiting_for_"+label] += overlap
                hotspots[link]["queue"] += wait
                ready = record["arrival"]
            first_tick = bisect_right(ticks,start+1e-10)-1
            wire = matching[0][0]["wire"]
            key = first_tick, flow["src"], flow["dst"], wire
            if key not in shortest_cache:
                shortest_cache[key] = shortest(plan, active[first_tick], key[1], key[2], wire,
                                                set() if plan["allow_ground_transit"] else ground)
            base = sum(r["propagation"]+r["serialization"] for r in matching[0])
            excess = base-shortest_cache[key] if shortest_cache[key] is not None else None
            measurements.update({"total":end-start,"actual_no_queue_path":base})
            error = end-start - sum(measurements[k+"_queue"]+measurements[k+"_propagation"]+
                                   measurements[k+"_serialization"] for k in ("ground","isl"))
            metrics.append({"packet":int(packet["packet_id"]), "hops":len(links),
                            "ms":{k:v*1000 for k,v in measurements.items()},
                            "route_excess_ms":None if excess is None else excess*1000,
                            "path_changed_vs_send_snapshot":changed_since_send,
                            "path_table_mismatch_at_enqueue":disagrees_with_forwarding_table,
                            "reconstruction_error_ns":error*1e9})
    fields=sorted({k for row in metrics for k in row["ms"]})
    largest=sorted(hotspots.items(),key=lambda kv:kv[1]["queue"],reverse=True)[:8]
    return {"late_delivered":len(metrics)+len(misses),"matched":len(metrics),"unmatched_packet_ids":misses,
            "components_ms":{f:summarize_values([r["ms"].get(f,0) for r in metrics]) for f in fields},
            "path_excess_vs_no_queue_send_snapshot_ms":summarize_values([r["route_excess_ms"] for r in metrics if r["route_excess_ms"] is not None]),
            "max_abs_reconstruction_error_ns":max(abs(r["reconstruction_error_ns"]) for r in metrics),
            "path_changed_vs_send_snapshot":sum(r["path_changed_vs_send_snapshot"] for r in metrics),
            "path_table_mismatch_at_enqueue":sum(r["path_table_mismatch_at_enqueue"] for r in metrics),
            "late_even_on_observed_path_without_queues":sum(r["ms"]["actual_no_queue_path"] > 100 for r in metrics),
            "top_links":[{"link":lid,"from":link_names[lid][direction],"to":link_names[lid][1-direction],
                          "sum_ms":{k:v*1000 for k,v in counts.items()}} for (lid,direction),counts in largest],
            "packets":metrics}


CLASSES = ("CONTROL","REALTIME","BULK")

if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("runs/final_evaluation/simulations"))
    parser.add_argument("--output",type=Path,default=Path("runs/symbolic_v2/v1_late_realtime.json"))
    args=parser.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    report={p:attribute(args.root/"test"/"test_004"/p) for p in ("ns_crpo","predictive")}
    write_json(args.output,report)
    for policy,row in report.items():
        print(policy,row["matched"],"/",row["late_delivered"],"matched")
        print({k:round(v["mean"],2) for k,v in row["components_ms"].items()})

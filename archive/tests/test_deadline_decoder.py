"""Regression checks for the experimental deadline router."""
import unittest

from packet_backend.controller import validate_routes
from packet_backend.learning.deadline_decoder import DeadlineResidualDecoder
from packet_backend.qos import CLASSES, normalize


def observation(edges, flows, *, time_s=0, generated=None, queued=None):
    return {
        "time_s": time_s, "nodes": list(range(4)), "non_transit_nodes": [],
        "destinations": [3], "qos": normalize({"scheduler": "hybrid_edf_drr"}),
        "links": [{"id": i,"a": a,"b": b,"delay_s": delay,"capacity_bps": 2_000_000}
                  for i,(a,b,delay) in enumerate(edges)],
        "active_flows": flows,
        "flow_telemetry": {f["id"]: {"udp_generated":(generated or {}).get(f["id"],0)} for f in flows},
        "queues": [{"link_id": i,"direction": d,"classes": {
            c: {"arrived_bytes":0,"packets":0,"bytes":(queued or {}).get((i,d,c),0)}
            for c in CLASSES}} for i in range(len(edges)) for d in (0,1)],
    }


def flow(fid, cls):
    return {"id":fid,"src":0,"dst":3,"class_id":cls,"protocol":"udp",
            "size":(128,800,1200)[cls],"deadline_s":(.075,.100,None)[cls],"min_goodput_bps":0}


class DeadlineDecoderTests(unittest.TestCase):
    def test_queue_prediction_changes_route_and_keeps_connected_trees(self):
        edges = [(0,1,.010),(1,3,.020),(0,2,.021),(2,3,.021)]
        f = flow(1,1)
        decoder = DeadlineResidualDecoder()
        first = observation(edges,[f])
        self.assertEqual(decoder(first)[1,0,3],1)
        later = observation(edges,[f],time_s=.05,queued={(0,0,"REALTIME"):20_000})
        routes = decoder(later)
        validate_routes(routes,later,require_demands=True)
        self.assertEqual(routes[1,0,3],2)
        self.assertFalse(decoder.last_diagnostics["deadline_estimates"][0]["predicted_late"])

    def test_picks_least_tardy_path_when_all_paths_are_late(self):
        edges = [(0,1,.060),(1,3,.060),(0,2,.088),(2,3,.088)]
        obs = observation(edges,[flow(1,1)])
        decoder = DeadlineResidualDecoder()
        routes = decoder(obs)
        self.assertEqual(routes[1,0,3],1)
        self.assertTrue(decoder.last_diagnostics["deadline_estimates"][0]["predicted_late"])
        validate_routes(routes,obs,require_demands=True)

    def test_reserved_urgent_demand_changes_bulk_next_hop(self):
        edges = [(0,1,.010),(1,3,.010),(0,2,.011),(2,3,.011)]
        flows = [flow(1,0),flow(2,2)]
        decoder = DeadlineResidualDecoder()
        decoder(observation(edges,flows))
        obs = observation(edges,flows,time_s=.05,generated={1:65,2:20})
        routes = decoder(obs)
        self.assertEqual(routes[0,0,3],1)
        self.assertEqual(routes[2,0,3],2)
        validate_routes(routes,obs,require_demands=True)

"""Current-state routing and the synchronous observation/action protocol."""
from copy import deepcopy
import heapq
import json
from pathlib import Path
import time

from packet_backend.engine_session import EngineProtocolError, EngineSession


def _dijkstra(observation, congestion=False):
    # Reverse adjacency: cost stored at b is the cost of the directed a -> b edge.
    reverse = [[] for _ in observation['nodes']]
    queues = {(q['link_id'], q['direction']): q['bytes'] for q in observation['queues']}
    for edge in observation['links']:
        a, b, delay = edge['a'], edge['b'], edge['delay_s']
        forward = delay + (queues.get((edge['id'], 0), 0)*8/edge['capacity_bps'] if congestion else 0)
        backward = delay + (queues.get((edge['id'], 1), 0)*8/edge['capacity_bps'] if congestion else 0)
        reverse[b].append((a, forward))
        reverse[a].append((b, backward))
    routes = {}
    for destination in observation['destinations']:
        distance = {destination: 0.0}
        pending = [(0.0, destination)]
        while pending:
            cost, node = heapq.heappop(pending)
            if cost != distance[node]:
                continue
            if node != destination and node in observation.get('non_transit_nodes',[]):
                continue
            for neighbor, edge_cost in sorted(reverse[node]):
                candidate = cost + edge_cost
                if candidate < distance.get(neighbor, float('inf')):
                    distance[neighbor] = candidate
                    routes[neighbor, destination] = node
                    heapq.heappush(pending, (candidate, neighbor))
    return routes


def shortest_routes(observation: dict) -> dict[tuple[int, int], int]:
    """Propagation-weighted Dijkstra with stable tie breaking."""
    return _dijkstra(observation)


def congestion_routes(observation: dict) -> dict[tuple[int, int], int]:
    """Current propagation + directed queued wire bytes / link capacity."""
    return _dijkstra(observation, congestion=True)


POLICIES = {'propagation': shortest_routes, 'congestion': congestion_routes}


LEARNED_POLICIES = ('linear_q', 'am_ddqn')
BENCHMARK_POLICIES = (*POLICIES, 'qos_current', 'lifetime', 'queue_forecast', 'predictive',
                      'simpler_rl', 'ns_crpo', *LEARNED_POLICIES)
SELECTION_PATH = Path('models/policy_registry.json')


def selected_checkpoint(policy, selection=SELECTION_PATH):
    try:
        choice = json.loads(Path(selection).read_text())['selected'][policy]
    except (FileNotFoundError, KeyError) as exc:
        raise ValueError(f"Specify a trained {policy} checkpoint or generate {selection}") from exc
    from packet_backend.checksums import compute_file_hash
    checkpoint = Path(choice['checkpoint'])
    if compute_file_hash(checkpoint) != choice['sha256']:
        raise ValueError(f"Selected checkpoint hash mismatch: {checkpoint}")
    return checkpoint


def policy_name(policy):
    return getattr(policy, "name", f"{policy.__module__}.{getattr(policy, '__qualname__', type(policy).__qualname__)}")


def resolve_policy(policy, plan=None, output=None):
    if callable(policy):
        return policy
    from packet_backend.predictive import MODES, PredictivePolicy
    if policy in MODES:
        from packet_backend.prediction import OrbitalForecaster
        orbital = None
        if plan and plan.get('topology_source') == 'skyfield_sgp4' and policy in ('lifetime', 'predictive'):
            from constellation.omm import get_satellite_data
            source = plan['source_scenario']
            orbital = OrbitalForecaster(get_satellite_data(csv_file=output/'constellation.csv'), source['epoch'],
                                        source['links'], source['ground_stations'], plan['prediction'],
                                        orbital_start_s=source.get('orbital_start_s',0), topology_step_s=source['step_s'])
        return PredictivePolicy(policy, plan['prediction'], orbital)
    if policy == 'simpler_rl':
        from packet_backend.learning.simpler_rl import SimplerRLPolicy
        checkpoint = Path('results/simpler_rl/checkpoint.json')
        return SimplerRLPolicy(weight_file=checkpoint if checkpoint.is_file() else None)
    if policy.startswith('learned:') or policy.startswith('ns_crpo:') or policy == 'ns_crpo':
        if ':' in policy:
            name, checkpoint = policy.split(':', 1)
        else:
            name, checkpoint = 'ns_crpo', 'results/learning_nscrpo/best_model.pt'
        from packet_backend.learning.policy_adapter import LearnedPolicy
        orbital = None
        if plan and plan.get('topology_source') == 'skyfield_sgp4':
            from constellation.omm import get_satellite_data
            from packet_backend.prediction import OrbitalForecaster
            source = plan['source_scenario']
            orbital = OrbitalForecaster(get_satellite_data(csv_file=output/'constellation.csv'), source['epoch'],
                                        source['links'], source['ground_stations'], plan['prediction'],
                                        orbital_start_s=source.get('orbital_start_s',0), topology_step_s=source['step_s'])
        return LearnedPolicy(checkpoint, plan.get('prediction', {}) if plan else {}, orbital, strict=True, name=name)
    name, _, checkpoint = policy.partition(':')
    if name in LEARNED_POLICIES:
        checkpoint = Path(checkpoint) if checkpoint else selected_checkpoint(name)
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Missing {name} checkpoint: {checkpoint}")
        orbital = None
        if plan and plan['topology_source'] == 'skyfield_sgp4':
            from constellation.omm import get_satellite_data
            from packet_backend.prediction import OrbitalForecaster
            source = plan['source_scenario']
            orbital = OrbitalForecaster(
                get_satellite_data(csv_file=output / 'constellation.csv'), source['epoch'],
                source['links'], source['ground_stations'], plan['prediction'],
                orbital_start_s=source.get('orbital_start_s', 0), topology_step_s=source['step_s'],
            )
        prediction = plan['prediction'] if plan else {}
        if name == 'linear_q':
            from packet_backend.learning.linear_q import LinearQPolicy
            return LinearQPolicy(weight_file=checkpoint, orbital_forecaster=orbital,
                                 prediction_config=prediction)
        if name == 'am_ddqn':
            from packet_backend.learning.am_ddqn import AMDDNNPolicy
            return AMDDNNPolicy(checkpoint, prediction, orbital=orbital)
        raise ValueError(f"No production loader registered for learned policy: {name}")
    if policy not in POLICIES:
        raise ValueError(f'Unknown routing policy: {policy}')
    return POLICIES[policy]


def validate_demand_reachability(routes: dict, observation: dict) -> dict:
    """Verify every physically reachable active demand (and TCP reverse ACK) has a valid path.

    Returns a summary dict with 'reachable_demands', 'disconnected_demands', and 'omitted_reachable'.
    Raises ValueError if any reachable active demand is omitted or broken when strict.
    """
    non_transit = set(observation.get('non_transit_nodes', []))
    adj = {i: [] for i in range(len(observation['nodes']))}
    for edge in observation['links']:
        adj[edge['a']].append(edge['b'])
        adj[edge['b']].append(edge['a'])

    def is_reachable(src: int, dst: int) -> bool:
        if src == dst:
            return True
        visited = {src}
        stack = [src]
        while stack:
            u = stack.pop()
            for v in adj[u]:
                if v == dst:
                    return True
                if v not in visited and v not in non_transit:
                    visited.add(v)
                    stack.append(v)
        return False

    is_class = any(len(key) == 3 for key in routes)
    demands = []
    for f in observation.get('active_flows', []):
        c = f['class_id'] if is_class else None
        demands.append((c, f['src'], f['dst']))
        if f.get('protocol') == 'tcp':
            demands.append((c, f['dst'], f['src']))

    reachable = 0
    disconnected = 0
    omitted_reachable = []
    for c, src, dst in set(demands):
        if not is_reachable(src, dst):
            disconnected += 1
            continue
        reachable += 1
        key = (c, src, dst) if is_class else (src, dst)
        if key not in routes:
            omitted_reachable.append(key)

    return {
        'reachable_demands': reachable,
        'disconnected_demands': disconnected,
        'omitted_reachable': omitted_reachable,
    }


def validate_routes(routes: dict, observation: dict, *, require_demands: bool = False) -> None:
    """Reject unavailable edges, duplicate/unknown endpoints, dead ends and cycles."""
    if any(len(key)==3 for key in routes):
        if any(len(key)!=3 or key[0] < 0 for key in routes):
            raise ValueError('Invalid or mixed class/flow routing keys')
        for kind in sorted({key[0] for key in routes}):
            validate_routes({(src,dst):nxt for (group,src,dst),nxt in routes.items() if group==kind}, observation, require_demands=False)
        if require_demands:
            reach = validate_demand_reachability(routes, observation)
            if reach['omitted_reachable']:
                raise ValueError(f"Policy omitted reachable active demands: {reach['omitted_reachable'][:5]}")
        return
    edges = {frozenset((edge['a'], edge['b'])) for edge in observation['links']}
    nodes = set(range(len(observation['nodes'])))
    destinations = set(observation['destinations'])
    non_transit = set(observation.get('non_transit_nodes', []))
    for (src, dst), nxt in routes.items():
        if src not in nodes or dst not in destinations or nxt not in nodes or src == dst:
            raise ValueError('Policy returned invalid routing endpoints')
        if frozenset((src, nxt)) not in edges:
            raise ValueError('Policy selected an unavailable link')
        if nxt != dst and nxt in non_transit:
            raise ValueError('Policy routes through a non-transit ground station')
    verified = {dst: {dst} for dst in destinations}
    for src, dst in routes:
        path = set()
        reached = verified[dst]
        current = src
        while current not in reached:
            if current in path:
                raise ValueError('Policy created a forwarding loop')
            path.add(current)
            try:
                current = routes[current, dst]
            except KeyError as exc:
                raise ValueError('Policy created a forwarding dead end') from exc
        reached.update(path)
    if require_demands:
        reach = validate_demand_reachability(routes, observation)
        if reach['omitted_reachable']:
            raise ValueError(f"Policy omitted reachable active demands: {reach['omitted_reachable'][:5]}")


def execute(binary: Path, plan: dict, output: Path, policy=shortest_routes, timeout_s=120, observer=None, *, record=True, message_source=None) -> dict:
    if hasattr(policy, 'reset'):
        policy.reset()
    records = []
    timings = []
    terminal = None
    with EngineSession(binary, plan, output, timeout_s) as session:
        for snapshot in plan['snapshots']:
            kind, observation = session.read_observation()
            if kind != 'STATE':
                raise EngineProtocolError(f"Expected STATE at {snapshot['time_s']}, got {kind}")
            if message_source is not None and (messages := message_source(observation)):
                session.inject_messages(messages, observation)
            queues, links = observation['queues'], observation['links']
            start = time.perf_counter()
            routes = policy(observation)
            if plan['class_routing'] and all(len(key)==2 for key in routes):
                routes = {(c,src,dst):nxt for c in range(3) for (src,dst),nxt in routes.items()}
            if not plan['class_routing'] and any(len(key)!=2 for key in routes):
                raise ValueError('Class routing actions require prediction configuration')
            validate_routes(routes, observation, require_demands=plan['telemetry_v2'])
            rows = [(*key, nxt) for key, nxt in sorted(routes.items())]
            session.send_routes(routes, getattr(policy, 'flow_splits', None),
                                getattr(policy, 'scheduler_weights', None))
            timings.append({'time_s': observation['time_s'],
                            'decision_seconds': time.perf_counter() - start,
                            'inference_seconds': getattr(policy, 'inference_seconds', None)})
            if observer is not None:
                viewer = {**observation}
                if plan['class_routing']:
                    viewer.update(class_routes=[(*key,n) for key,n in sorted(routes.items())],
                                  routes=[(a,b,n) for (c,a,b),n in sorted(routes.items()) if c==2])
                else:
                    viewer['routes'] = [(a,b,n) for (a,b),n in sorted(routes.items())]
                if hasattr(policy,'last_diagnostics'):
                    viewer['prediction'] = deepcopy(policy.last_diagnostics)
                if hasattr(policy, 'checkpoint_path'):
                    viewer['learned_routing'] = {**timings[-1], 'checkpoint': str(policy.checkpoint_path),
                                                 'diagnostics': deepcopy(getattr(policy, 'last_diagnostics', {}))}
                observer(viewer)
            if not record:
                continue
            if records and rows == records[-1].get('class_routes',records[-1]['routes']):
                rows = records[-1].get('class_routes',records[-1]['routes'])
            entry = {**observation, 'routes':rows}
            if plan['class_routing']:
                entry['class_routes'] = rows
                entry['routes'] = [row[1:] for row in rows if row[0]==2]
            if hasattr(policy, 'last_diagnostics'):
                entry['prediction'] = deepcopy(policy.last_diagnostics)
            if not plan['record_control_details']:
                entry['recording_mode'] = 'compact'
                entry['queues'] = [{'link_id':q['link_id'],'direction':q['direction'],
                                     'classes':{name:{'bytes':v['bytes']} for name,v in q.get('classes',{}).items()}} for q in queues]
                entry['links'] = [{'id':e['id'],'delay_s':e['delay_s']} for e in links]
                if 'prediction' in entry:
                    report = entry['prediction']
                    if 'queue_forecasts' in report:
                        report['queue_forecasts'] = [{**{k:q[k] for k in ('link_id','direction','at_s')},
                                                     'classes':{name:{k:v[k] for k in ('current_bytes','predicted_bytes')} for name,v in q['classes'].items()}} for q in report['queue_forecasts']]
                    if 'link_forecasts' in report:
                        report['link_forecasts'] = [{k:e[k] for k in ('link_id','lifetime_upper_s','samples')} for e in report['link_forecasts']]
            records.append(entry)
        if plan['telemetry_v2']:
            kind, terminal = session.read_observation()
            if kind != 'TERMINAL':
                raise EngineProtocolError(f"Expected LEO6 terminal telemetry, got {kind}")
        if session.read_observation()[0] != 'DONE':
            raise EngineProtocolError('Engine did not finish cleanly')
    if record:
        (output / 'control.json').write_text(json.dumps(records, separators=(',', ':')) + '\n')
        (output / 'routing_timing.json').write_text(json.dumps(timings, indent=2) + '\n')
    return {'observations': records, 'terminal': terminal,
            'controller_wall_seconds': sum(row['decision_seconds'] for row in timings)}





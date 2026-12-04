"""Current-state routing and the synchronous observation/action protocol."""
from copy import deepcopy
import heapq
import json
from pathlib import Path
from queue import Queue, Empty
import subprocess
from threading import Thread
import time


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


def policy_name(policy):
    return getattr(policy, "name", f"{policy.__module__}.{getattr(policy, '__qualname__', type(policy).__qualname__)}")


def resolve_policy(policy, plan=None, output=None):
    if callable(policy):
        return policy
    from packet_backend.predictive import MODES, PredictivePolicy
    if policy in MODES:
        from packet_backend.prediction import OrbitalForecaster
        orbital = None
        if plan['topology_source'] == 'skyfield_sgp4' and policy in ('lifetime', 'predictive'):
            from constellation.omm import get_satellite_data
            source = plan['source_scenario']
            orbital = OrbitalForecaster(get_satellite_data(csv_file=output/'constellation.csv'), source['epoch'],
                                        source['links'], source['ground_stations'], plan['prediction'],
                                        orbital_start_s=source.get('orbital_start_s',0), topology_step_s=source['step_s'])
        return PredictivePolicy(policy, plan['prediction'], orbital)
    if policy in ('simpler_rl', 'linear_heuristic'):
        from packet_backend.learning.simpler_rl import SimplerRLPolicy
        return SimplerRLPolicy()
    if policy.startswith('linear_q:'):
        _, weight_file = policy.split(':', 1)
        from packet_backend.learning.simpler_rl import LinearQPolicy
        from packet_backend.prediction import OrbitalForecaster
        orbital = None
        if plan and plan.get('topology_source') == 'skyfield_sgp4':
            from constellation.omm import get_satellite_data
            source = plan['source_scenario']
            orbital = OrbitalForecaster(get_satellite_data(csv_file=output/'constellation.csv'), source['epoch'],
                                        source['links'], source['ground_stations'], plan['prediction'],
                                        orbital_start_s=source.get('orbital_start_s',0), topology_step_s=source['step_s'])
        return LinearQPolicy(weight_file=weight_file, orbital_forecaster=orbital, prediction_config=plan.get('prediction', {}) if plan else {})
    if policy.startswith('learned:') or policy.startswith('ns_crpo:') or policy == 'ns_crpo':
        if ':' in policy:
            name, checkpoint = policy.split(':', 1)
        else:
            name, checkpoint = 'ns_crpo', 'results/learning_nscrpo/best_model.pt'
        from packet_backend.learning.policy_adapter import LearnedPolicy
        from packet_backend.prediction import OrbitalForecaster
        orbital = None
        if plan and plan.get('topology_source') == 'skyfield_sgp4':
            from constellation.omm import get_satellite_data
            source = plan['source_scenario']
            orbital = OrbitalForecaster(get_satellite_data(csv_file=output/'constellation.csv'), source['epoch'],
                                        source['links'], source['ground_stations'], plan['prediction'],
                                        orbital_start_s=source.get('orbital_start_s',0), topology_step_s=source['step_s'])
        return LearnedPolicy(checkpoint, plan.get('prediction', {}) if plan else {}, orbital, strict=True, name=name)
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
        if any(len(key)!=3 or key[0] not in (0,1,2) for key in routes):
            raise ValueError('Invalid or mixed class routing keys')
        for c in range(3):
            validate_routes({(src,dst):nxt for (kind,src,dst),nxt in routes.items() if kind==c}, observation, require_demands=False)
        if require_demands:
            reach = validate_demand_reachability(routes, observation)
            if reach['omitted_reachable']:
                raise ValueError(f"Policy omitted reachable active demands: {reach['omitted_reachable'][:5]}")
        return
    edges = {frozenset((edge['a'], edge['b'])) for edge in observation['links']}
    nodes = set(range(len(observation['nodes'])))
    for (src, dst), nxt in routes.items():
        if src not in nodes or dst not in observation['destinations'] or nxt not in nodes or src == dst:
            raise ValueError('Policy returned invalid routing endpoints')
        if frozenset((src, nxt)) not in edges:
            raise ValueError('Policy selected an unavailable link')
        seen = {src}
        current = nxt
        while current != dst:
            if current in seen:
                raise ValueError('Policy created a forwarding loop')
            seen.add(current)
            if current in observation.get('non_transit_nodes',[]):
                raise ValueError('Policy routes through a non-transit ground station')
            if (current, dst) not in routes:
                raise ValueError('Policy created a forwarding dead end')
            current = routes[current, dst]
    if require_demands:
        reach = validate_demand_reachability(routes, observation)
        if reach['omitted_reachable']:
            raise ValueError(f"Policy omitted reachable active demands: {reach['omitted_reachable'][:5]}")


def execute(binary: Path, plan: dict, output: Path, policy=shortest_routes, timeout_s=120, observer=None) -> dict:
    if hasattr(policy, 'reset'):
        policy.reset()
    destinations = sorted({f['dst'] for f in plan['flows']} | {f['src'] for f in plan['flows'] if f['protocol']=='tcp'})
    inbox = Queue()
    def reader(stream):
        for line in stream:
            inbox.put(line)
        inbox.put(None)
    def read():
        try:
            line = inbox.get(timeout=timeout_s)
        except Empty as exc:
            raise TimeoutError('ns-3 observation timed out') from exc
        if line is None:
            raise RuntimeError(f'ns-3 exited before completing its protocol; see {output / "engine.stderr"}')
        return line.strip()
    records = []
    control_seconds = 0.0
    with (output / 'engine.stderr').open('w') as errors:
        process = subprocess.Popen([str(binary), str(output/'engine.plan'), str(output)],
                                   stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors, text=True, bufsize=1)
        thread = Thread(target=reader, args=(process.stdout,), daemon=True)
        thread.start()
        try:
            for snapshot in plan['snapshots']:
                header = read().split()
                if len(header)!=3 or header[0]!='STATE' or abs(float(header[1])-snapshot['time_s'])>1e-8:
                    raise RuntimeError(f'Unexpected engine observation: {header}')
                if int(header[2]) != len(plan['links'])*2:
                    raise RuntimeError('Engine queue observation count mismatch')
                queues = []
                for _ in range(int(header[2])):
                    row = list(map(int, read().split()))
                    link, direction, packets, size = row[:4]
                    queue = {'link_id':link,'direction':direction,'packets':packets,'bytes':size}
                    if plan['qos']:
                        if len(row) != 19:
                            raise RuntimeError('Missing class queue observation')
                        queue['classes'] = {name: {'packets':row[4+2*i], 'bytes':row[5+2*i]}
                                            for i, name in enumerate(('CONTROL','REALTIME','BULK'))}
                        for i, name in enumerate(('CONTROL','REALTIME','BULK')):
                            queue['classes'][name].update(zip(('arrived_bytes','served_bytes','rejected_bytes'), row[10+3*i:13+3*i]))
                    queues.append(queue)
                if read()!='END':
                    raise RuntimeError('Invalid observation terminator')
                links = [{**plan['links'][edge['id']], 'delay_s':edge['delay_s']} for edge in snapshot['links']]
                observation = {'time_s':float(header[1]), 'nodes':list(plan['nodes']), 'links':links,
                               'queues':queues, 'destinations':destinations, 'qos':plan['qos'],
                               'non_transit_nodes': [] if plan['allow_ground_transit'] else [i for i,n in enumerate(plan['nodes']) if n in {gs[0] for gs in plan['source_scenario'].get('ground_stations',[])}]}
                if plan['class_routing']:
                    observation['mtu_bytes'] = plan['mtu_bytes']
                    observation['active_flows'] = [{key:f[key] for key in ('id','src','dst','class_id','flow_type','protocol','size','deadline_s','min_goodput_bps')}
                                                   for f in plan['flows'] if f['start'] <= observation['time_s'] < f['end']
                                                   and (f['protocol']=='tcp' or f['rate']>0)]
                start = time.perf_counter()
                routes = policy(observation)
                if plan['class_routing'] and all(len(key)==2 for key in routes):
                    routes = {(c,src,dst):nxt for c in range(3) for (src,dst),nxt in routes.items()}
                if not plan['class_routing'] and any(len(key)!=2 for key in routes):
                    raise ValueError('Class routing actions require prediction configuration')
                validate_routes(routes, observation)
                control_seconds += time.perf_counter()-start
                if observer is not None:
                    viewer = {**observation}
                    if plan['class_routing']:
                        viewer.update(class_routes=[(*key,n) for key,n in sorted(routes.items())],
                                      routes=[(a,b,n) for (c,a,b),n in sorted(routes.items()) if c==2])
                    else:
                        viewer['routes'] = [(a,b,n) for (a,b),n in sorted(routes.items())]
                    if hasattr(policy,'last_diagnostics'):
                        viewer['prediction'] = {'decisions':deepcopy(policy.last_diagnostics.get('decisions',[]))}
                    observer(viewer)
                rows = [(*key,nxt) for key,nxt in sorted(routes.items())]
                process.stdin.write(f'ROUTES {len(rows)}\n'+''.join(' '.join(map(str,row))+'\n' for row in rows))
                process.stdin.flush()
                if records and rows == records[-1].get('class_routes',records[-1]['routes']):
                    rows = records[-1].get('class_routes',records[-1]['routes'])
                record = {**observation, 'routes':rows}
                if plan['class_routing']:
                    record['class_routes'] = rows
                    record['routes'] = [row[1:] for row in rows if row[0]==2]
                if hasattr(policy, 'last_diagnostics'):
                    record['prediction'] = deepcopy(policy.last_diagnostics)
                if not plan['record_control_details']:
                    record['recording_mode'] = 'compact'
                    record['queues'] = [{'link_id':q['link_id'],'direction':q['direction'],
                                         'classes':{name:{'bytes':v['bytes']} for name,v in q.get('classes',{}).items()}} for q in queues]
                    record['links'] = [{'id':e['id'],'delay_s':e['delay_s']} for e in links]
                    if 'prediction' in record:
                        report = record['prediction']
                        if 'queue_forecasts' in report:
                            report['queue_forecasts'] = [{**{k:q[k] for k in ('link_id','direction','at_s')},
                                                         'classes':{name:{k:v[k] for k in ('current_bytes','predicted_bytes')} for name,v in q['classes'].items()}} for q in report['queue_forecasts']]
                        if 'link_forecasts' in report:
                            report['link_forecasts'] = [{k:e[k] for k in ('link_id','lifetime_upper_s','samples')} for e in report['link_forecasts']]
                records.append(record)
            if read()!='DONE':
                raise RuntimeError('Engine did not finish cleanly')
            process.stdin.close()
            if process.wait(timeout=timeout_s):
                raise RuntimeError(f'ns-3 failed; see {output / "engine.stderr"}')
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            thread.join(timeout=5)
            process.stdout.close()
            if not process.stdin.closed:
                process.stdin.close()
    (output/'control.json').write_text(json.dumps(records,indent=2)+'\n')
    return {'observations':records, 'controller_wall_seconds':control_seconds}

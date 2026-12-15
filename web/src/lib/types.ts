export type ClassName = "CONTROL" | "REALTIME" | "BULK";
export type View = "mission" | "studio" | "library" | "compare" | "policies";
export interface Traffic {
  flow_id: number;
  flow_type: ClassName;
  protocol: "udp" | "tcp";
  src: string;
  dst: string;
  start_time: number;
  end_time: number;
  packet_size_bytes: number;
  data_rate_bps?: number;
  max_bytes?: number;
  deadline_s?: number;
  min_goodput_bps?: number;
}
export interface Scenario {
  schema_version: 1;
  epoch: string;
  seed: number;
  duration_s: number;
  step_s: number;
  control_interval_s: number;
  orbital_start_s: number;
  constellation: {
    n_planes: number;
    sats_per_plane: number;
    inclination: number;
    altitude_km: number;
    phasing_f?: number;
  };
  ground_stations: [string, number, number, number][];
  links: Record<string, number | boolean>;
  network: Record<string, number>;
  qos: Record<string, unknown>;
  prediction: Record<string, number>;
  flows: Traffic[];
  allow_ground_transit?: boolean;
  record_control_details?: boolean;
}
export interface NodeData {
  id: number;
  name: string;
  kind: "satellite" | "ground" | "network";
  coordinates: number[] | null;
}
export interface LinkData {
  id: number;
  a: number;
  b: number;
  delay_s: number;
  capacity_bps: number;
  queue_packets: number;
}
export interface ClassMetrics {
  generated: number;
  delivered: number;
  dropped: number;
  in_flight: number;
  delivered_bytes: number;
  goodput_bps: number;
  delay_p95_s: number | null;
  deadline_success: number | null;
}
export interface Metrics {
  generated: number;
  delivered: number;
  dropped: number;
  in_flight: number;
  delivered_bytes: number;
  goodput_bps: number;
  delay_mean_s: number | null;
  delay_p95_s: number | null;
  delivery_ratio: number | null;
  classes: Record<ClassName, ClassMetrics>;
}
export interface FlowRoute {
  id: number;
  flow_type: ClassName;
  src: number;
  dst: number;
  path: number[];
  alternate_path?: number[] | null;
  primary_share?: number | null;
}
export interface SendMessage {
  source: string;
  destination: string;
  traffic_class: ClassName;
  start_s?: number;
}
export interface MessageResult {
  packet_id: number;
  status: string;
  delay_s: number | null;
  deadline_met: boolean | null;
  reason: string;
  path: string[];
  computed_path_at_send: string[];
  computed_changes: {time_s: number; path: string[]}[];
}
export interface RoutingTiming {
  checkpoint: string;
  inference_seconds: number | null;
  decision_seconds: number;
  diagnostics?: {
    action_index?: number;
    action_share?: number;
    primary_share?: number;
    available_action_shares?: number[];
    q_values_by_share?: Record<string, number>;
    parameter_count?: number;
    scheduler_update_command_sent?: boolean;
  } | null;
}
export interface Frame {
  time_s: number;
  positions: number[][];
  links: LinkData[];
  metrics: Metrics | null;
  routes: FlowRoute[];
  queues: {
    link_id: number;
    direction: number;
    packets?: number;
    bytes?: number;
  }[];
  learned_routing?: RoutingTiming | null;
  messages?: MessageResult[];
  forecast?: {
    flow_id: number;
    estimated_delay_s: number | null;
    deadline_at_risk: boolean;
    fallback: boolean;
  }[];
}
export interface RunEvent {
  time_s: number;
  kind: string;
  title: string;
  detail: string;
}
export interface Replay {
  schema_version: 1;
  id: string;
  name: string;
  status: string;
  policy: string | null;
  scenario: Scenario;
  nodes: NodeData[];
  duration_s: number;
  frames: Frame[];
  events: RunEvent[];
  source: string;
  scenario_hash?: string;
  result_hash?: string;
  calibration?: string | null;
  calibration_name?: string | null;
  calibration_sha256?: string | null;
  source_hashes?: Record<string, string>;
  frame: string;
  units: string;
  bundled?: boolean;
  capabilities: { metrics: boolean; geometry: boolean; forecast: boolean };
  summary?: {
    bulk_jain_active_goodput?: number | null;
    bulk_service?: {
      max_backlogged_service_gap_s?: number;
      threshold_s?: number;
    };
  };
  unsent_messages?: {id: string; source: string; destination: string}[];
  model_checkpoint?: {path: string; sha256: string} | null;
  messages?: MessageResult[];
  total_frames?: number;
  sampled?: boolean;
}
export interface RunRecord {
  id: string;
  name: string;
  status: string;
  policy: string;
  created_at: string;
  scenario_hash?: string;
  calibration?: string | null;
  calibration_name?: string | null;
  calibration_sha256?: string | null;
  duration_s: number;
  metrics: Metrics | null;
  error?: string;
  progress?: number;
  command_requested?: string | null;
  wall_seconds?: number;
}
export interface Policy {
  id: string;
  label: string;
  kind: "heuristic" | "learned";
  available: boolean;
  checkpoint_required: boolean;
  checkpoint?: string | null;
  error?: string | null;
  observation_version: number;
  action_version: number;
}
export interface CalibrationProfile {
  id: string;
  name: string;
  version: string;
  calibration_sha256: string;
  validation_passed: boolean;
  test_passed?: boolean;
  window_benchmark_passed?: boolean;
  window_benchmark_count?: number;
  window_benchmark_passed_count?: number;
}
export interface Capabilities {
  policies: Policy[];
  calibrations?: CalibrationProfile[];
  engine_available: boolean;
  training_available: boolean;
  version: string;
}
export interface LiveSnapshot {
  run: RunRecord;
  frame?: Frame;
  nodes?: NodeData[];
  events?: RunEvent[];
  sequence: number;
}

export interface Project {
  id: string
  name: string
  owner: string
  root: string
  spec: Record<string, unknown>
  status: string
  created_at: string
  updated_at: string
}

export interface Solution {
  id: string
  project_id: string
  name: string
  owner: string
  version: number
  status: string
  created_at: string
  updated_at: string
}

export interface SolutionVersion {
  solution_id: string
  version: number
  spec: Record<string, unknown>
  spec_hash: string
  created_by: string
  reason: string
  created_at: string
}

export interface Artifact {
  id: string
  solution_id: string
  version: number
  kind: string
  path: string
  sha256: string
  size: number
  created_at: string
}

export interface VersionQuality {
  version: number
  run_id: string
  accuracy: number
  recall: number | null
  fp: number
  fn: number
}

export interface QualityGate {
  status: 'pass' | 'warn' | 'fail'
  detail: string
  size?: number
  limits?: { max_fp: number; max_fn: number }
  baseline: VersionQuality | null
  candidate: VersionQuality | null
  introduced?: string[]
  fixed?: string[]
}

export interface EvaluationRecord {
  id: string
  source: 'truth' | 'regression'
  truth_path: string | null
  created_at: string
  truth_hash: string
  metrics: {
    matched: number
    unmatched_truth: number
    stale: string[]
    coverage: number
    accuracy: number | null
    false_positive_rate: number | null
    false_negative_rate: number | null
    mismatches: Array<{ file: string; expected: string; actual: string }>
  }
}

export interface BatchProfile {
  run_id: string
  total: number
  unique: number
  duplicates: number
  labeled_ok: number
  labeled_ng: number
  coverage: number
  predicted_ng_rate: number
  fp: number | null
  fn: number | null
  fpr: number | null
  fnr: number | null
  sampled: number
  median_gray: number
  bright_fraction: number
  dark_fraction: number
  highlight_rate: number
  focus_count: number
  median_focus: number | null
}

export interface StrategyStep {
  code: string
  title: string
  evidence: string
  verify: string
}

export interface BatchReport {
  strategy?: StrategyStep[]
  current: BatchProfile
  baseline: BatchProfile | null
  warnings: string[]
  comparison: {
    gray_tv: number
    shared: number
    same_model_and_params: boolean
    delta: Record<string, number | null>
  } | null
}

export interface RunRecord {
  id: string
  project_id: string
  owner: string
  solution_id: string | null
  solution_version: number | null
  spec_hash: string
  model_id: string
  model_hash: string
  input_hash: string
  input_manifest: Array<{ file: string; size: number; sha256: string; sample_id?: string }>
  params: Record<string, unknown>
  device: string
  status: string
  results: Array<{
    file: string
    sample_id?: string
    sha256: string
    score: number
    verdict: string
    defects: Array<{ type: string; bbox: number[]; score: number; area_ratio: number }>
    width: number
    height: number
    anomaly_ratio: number
  }>
  metrics: Record<string, unknown>
  error: string | null
  started_at: string
  finished_at: string | null
  seed: number | null
}

export interface TrainingHistory {
  active: Job[]
  dataset: Array<{
    id: string; name: string
    counts: Record<string, { OK: number; NG: number }>
  }>
  training: Array<{
    id: string; dataset_id: string; created_at: string; backend?: string; epochs?: number
    metrics: { selected: string; test: { accuracy: number; recall: number; fp: number; fn: number; box_ap50?: number; mask_ap50?: number } }
  }>
  model_details: Array<{ id: string; name: string; framework: string; available: boolean; training_id: string }>
}

export interface ImageQuality {
  dark_fraction: number
  bright_fraction: number
  focus: number | null
  analysis_size: [number, number]
  highlight: { bbox: [number, number, number, number]; fraction: number } | null
  hints: string[]
}

export interface SampleInspection {
  image_quality?: ImageQuality
  run_id: string
  file: string
  index: number
  sha256: string
  width: number
  height: number
  orientation: number
  gray_mean: number
  gray_range: number[]
  verdict: string
  score: number
  params: Record<string, number>
  region_count: number
  regions: Array<{ type: string; bbox: [number, number, number, number]; score: number }>
}

export interface DiagnosisSample {
  image_quality?: ImageQuality
  file: string
  score: number | null
  boxes: number
  gray_mean?: number
  gray_range?: number[]
}

export interface Diagnosis {
  groups: Array<{
    kind: string
    expected: string
    count: number
    total: number
    rate: number | null
    no_box: number
    types: [string, number][]
    examples: DiagnosisSample[]
    control: DiagnosisSample | null
  }>
  patches: Record<string, number>[]
  advice: string[]
}

export interface Experience {
  caution?: boolean
  error_match?: 'exact' | 'partial' | 'different' | 'unknown'
  replays?: {
    total: number
    improved: number
    unchanged: number
    regressed: number
    current: 'improved' | 'unchanged' | 'regressed' | null
  }
  id: string
  solution_id: string
  model_id: string
  before: VersionQuality
  after: VersionQuality
  ok: number
  ng: number
  unique_images: number
  base_params: Record<string, number>
  changes: Record<string, number>
  fixed: number
  introduced: number
  outcome: 'improved' | 'worse' | 'tradeoff' | 'unchanged'
  passed: boolean
}

export interface ReviewRoute {
  id: string
  reason: string
  local_calls: number
  local_model: string
  primary_calls: number
  budget: number
  destination?: string
  model?: string
  summary?: Record<string, number | boolean>
}

export interface JointResult {
  requests?: { limit: number; local: number; primary: number }
  route?: ReviewRoute
  primary?: { status: string; suggestion?: string }
  plan?: {
    checks: Array<{ source: string; source_id?: string; target: string; evidence: string; action: string }>
    steps: string[]
    gate_status: string
    objections: number
    incomplete: number
  }
  peers?: Array<{
    source: string
    target: string
    status: string
    position?: 'agree' | 'challenge' | 'uncertain'
    reason?: string
    verify?: string
  }>
  version: number
  run_id: string
  evidence_id: string
  decision: string
  roles: Array<{
    name: string
    facts: string[]
    fork?: { id: string; focus: string; used: number; limit: number }
    analysis_status?: 'ok' | 'timeout' | 'cancelled' | 'error'
    status?: 'ok' | 'timeout' | 'cancelled' | 'empty' | 'error' | 'oversized'
    suggestion?: string
  }>
}

export interface ExperimentReview {
  strategy?: StrategyStep[]
  evidence_id?: string
  experience_preview?: Experience | null
  experiences?: Array<Experience & { reason: string; same_set: boolean }>
  diagnosis?: Diagnosis
  version: number
  ready: boolean
  context_id: string | null
  model?: string
  unique_images?: number
  ok?: number
  ng?: number
  missing: string[]
  steps: string[]
  warnings: string[]
  run_id?: string
  errors: Array<{ file: string; expected: string; actual: string; kind: string }>
  gate: QualityGate | null
}

export interface RegressionGoal {
  max_fn: number
  max_fp: number
}

export interface Experiment {
  adaptive?: {
    goal?: RegressionGoal & { met: boolean; fn: number; fp: number }
    budget: number
    used: number
    stop: string
    evidence_id: string
    rounds: Array<{ index: number; best?: number; stale?: number; parent: number; reason: string; decision: string; fixed: number; introduced: number }>
  }
  experience_id?: string
  context_id: string
  id: string
  created_at: string
  context: { version: number; size: number; model_id: string; truth_hash: string }
  recommended: number | null
  note: string
  rows: Array<{
    index: number
    changes: Record<string, number>
    fixed?: string[]
    introduced?: string[]
    run_id: string
    fp: number
    fn: number
    accuracy: number
    recall: number | null
  }>
}

export interface Job {
  cancel_requested?: boolean
  finalizing?: boolean
  id: string
  owner: string
  kind: string
  status: string
  progress: number
  message: string
  metadata: Record<string, unknown>
  result: unknown
  error: string | null
  created_at: string
  started_at: string | null
  finished_at: string | null
}

export interface CameraInfo {
  id: string
  name: string
  type: string
  enabled: boolean
  available: boolean
  error?: string | null
  status?: Record<string, unknown>
}

export interface PLCInfo {
  id: string
  name: string
  type: string
  enabled: boolean
  available: boolean
  error?: string | null
  status?: Record<string, unknown>
}

export interface CycleRecord {
  cycle_id: string
  project_id: string
  owner: string
  cycle_index: number
  plc_id: string
  camera_id: string
  model_id: string
  solution_id: string | null
  snapshot_id: string
  status: string
  acquisition_id: string | null
  run_id: string | null
  verdict: string | null
  frames: string[]
  signals_after: Record<string, unknown>
  error: string | null
  started_at: string
  finished_at: string | null
}

export interface MCPServerInfo {
  id: string
  name: string
  url: string
  transport: string
  token_ref: string
  enabled: boolean
  allow: string[] | null
  risk_default: string
  available?: boolean
}

export interface SearchServiceStatus {
  state: string
  detail: string
  pid: number | null
}

export interface SessionPage {
  text: string
  next_offset: number | null
  references: Array<{
    id: string
    version: number | null
    status: 'verified' | 'historical' | 'mentioned' | 'invalid'
    detail: string
  }>
  unchecked_count: number
}

export interface SessionHit {
  session_id: string
  name: string
  updated_at: string
  number: number
  role: 'title' | 'user' | 'assistant'
  before: string
  match: string
  after: string
  offset: number
}

export interface SessionSummary {
  id: string
  name: string
  updated_at: string
  message_count: number
}

export interface BudgetLimits {
  max_requests: number
  max_tokens: number
  max_tool_calls: number
  max_seconds: number
  max_cost: number
  input_price_per_million: number
  output_price_per_million: number
}

export interface BudgetSnapshot {
  limits: BudgetLimits
  used: {
    requests: number
    prompt_tokens: number
    completion_tokens: number
    total_tokens: number
    tool_calls: number
    elapsed_seconds: number
    estimated_cost: number
  }
  remaining?: {
    requests: number | null
    tokens: number | null
    tool_calls: number | null
    seconds: number | null
    cost: number | null
  }
  stop_reason?: string | null
  blocked_reason?: string | null
}

export interface JobEvidence {
  verified?: boolean
  run_id?: string
  error?: string
  kind?: string
  legacy?: boolean
  status_only?: boolean
  input_hash?: string
  model_hash?: string
  spec_hash?: string
  training_id?: string
  dataset_id?: string
  experiment_id?: string
  solution_id?: string
  evidence_id?: string
  version?: number
  recommended?: number | null
  checkpoint_sha256?: string
}

export interface TaskSnapshot {
  status_code?: string
  status_label?: string
  next_action?: string
  segment_rounds?: number
  finished_at?: string
  id: string
  state: string
  updated_at?: string
  rounds?: number
  limit?: number
  last_success?: string
  last_success_round?: number
  pending?: string
  failures?: Record<string, string>
  decision_id?: string
  pause_reason?: string
  job_states?: Record<string, string>
  job_evidence?: Record<string, JobEvidence>
  task_budget?: BudgetSnapshot
}

export interface UsageToday {
  day?: string
  total_requests?: number
  prompt_tokens?: number
  completion_tokens?: number
  total_tokens?: number
}

export interface AuditItem {
  ts?: string
  user_id?: string
  event_type?: string
  target?: string
  outcome?: string
  detail?: string | Record<string, unknown>
}

export interface FeedbackRecord {
  revision?: number
  id: string
  project_id: string
  owner: string
  kind: string
  sample: string
  expected_verdict: string
  actual_verdict: string
  priority: string
  expected: string
  note: string
  solution_id: string | null
  solution_version: number | null
  baseline_run_id: string | null
  current_run_id: string | null
  status: string
  created_at: string
  updated_at: string
}

export interface RegressionEntry {
  sample: string
  expected_verdict: string
  feedback_id: string | null
  note: string
  added_at: string
}

export interface InfoResponse {
  name: string
  version: string
  user_id: string
  current_project_id: string | null
  model?: string
  multimodal?: boolean
  models: Array<{ id: string; name: string; framework: string; available: boolean; model_hash: string }>
}

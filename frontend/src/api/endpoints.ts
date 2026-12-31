import { api, apiDelete, apiPatch, apiPost, getToken } from './client'
import type {
  Artifact,
  AuditItem,
  BudgetSnapshot,
  TaskSnapshot,
  UsageToday,
  BatchReport,
  CameraInfo,
  CycleRecord,
  EvaluationRecord,
  Experiment,
  ExperimentReview,
  RegressionGoal,
  ReviewRoute,
  Experience,
  SampleInspection,
  TrainingHistory,
  FeedbackRecord,
  InfoResponse,
  Job,
  MCPServerInfo,
  PLCInfo,
  Project,
  QualityGate,
  RegressionEntry,
  RunRecord,
  SearchServiceStatus,
  SessionSummary,
  SessionHit,
  Solution,
  SolutionVersion,
} from './types'

export interface PreviewResponse {
  ok: boolean
  solution: Solution
  version: number
  spec: Record<string, unknown>
  spec_hash: string
  recent_runs: RunRecord[]
  latest_run: RunRecord | null
  overlays: string[]
  overlay_urls: string[]
  artifacts: Artifact[]
  verified: boolean
}

export interface SolutionDetail {
  solution: Solution
  spec: Record<string, unknown>
  spec_hash: string
  versions: SolutionVersion[]
  artifacts: Artifact[]
}

export interface StreamHandlers {
  onEvent: (event: string, payload: unknown) => void
  signal: AbortSignal
}

export interface UploadItem {
  file_id: string
  name: string
  size: number
  ext: string
  chars: number
  preview?: string
  mtime?: number
}

export async function uploadAttachment(pid: string, file: File): Promise<UploadItem & { ok: boolean }> {
  const form = new FormData()
  form.append('file', file)
  const headers: Record<string, string> = {}
  const token = getToken()
  if (token) headers.Authorization = `Bearer ${token}`
  const resp = await fetch(`/api/projects/${encodeURIComponent(pid)}/uploads`, {
    method: 'POST',
    headers,
    body: form,
  })
  if (!resp.ok) {
    let detail = `HTTP ${resp.status}`
    try {
      const data = await resp.json()
      detail = data.detail || data.error || detail
    } catch {
      /* ignore */
    }
    const err = new Error(detail) as Error & { status?: number }
    err.status = resp.status
    throw err
  }
  return resp.json()
}

export async function exportSessionMarkdown(sid: string, pid: string): Promise<string> {
  const headers: Record<string, string> = {}
  const token = getToken()
  if (token) headers.Authorization = `Bearer ${token}`
  const resp = await fetch(
    `/api/sessions/${encodeURIComponent(sid)}/export?project_id=${encodeURIComponent(pid)}`,
    { headers },
  )
  if (!resp.ok) {
    let detail = `HTTP ${resp.status}`
    try {
      const data = await resp.json()
      detail = data.detail || data.error || detail
      if (typeof detail !== 'string') detail = JSON.stringify(detail)
    } catch {
      /* ignore */
    }
    const err = new Error(detail) as Error & { status?: number }
    err.status = resp.status
    throw err
  }
  return resp.text()
}

export async function streamChat(
  message: string,
  handlers: StreamHandlers,
  images?: string[],
  attachments?: string[],
  projectId?: string | null,
): Promise<void> {
  const headers: Record<string, string> = { 'Content-Type': 'application/json' }
  const token = getToken()
  if (token) headers.Authorization = `Bearer ${token}`
  const payload: Record<string, unknown> = { message }
  if (projectId !== undefined) payload.project_id = projectId
  if (images && images.length) payload.images = images
  if (attachments && attachments.length) payload.attachments = attachments
  const resp = await fetch('/api/chat', {
    method: 'POST',
    headers,
    body: JSON.stringify(payload),
    signal: handlers.signal,
  })
  if (!resp.ok) {
    let detail = `HTTP ${resp.status}`
    try {
      const data = await resp.json()
      detail = data.detail || data.error || detail
    } catch {
      /* ignore */
    }
    const err = new Error(detail) as Error & { status?: number }
    err.status = resp.status
    throw err
  }
  if (!resp.body) throw new Error('未收到对话响应，请检查连接')
  const reader = resp.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  while (true) {
    const { done, value } = await reader.read()
    if (done) throw new Error('对话连接中断，回复可能不完整。请先核对任务状态，避免重复执行。')
    buffer += decoder.decode(value, { stream: true })
    let idx: number
    while ((idx = buffer.indexOf('\n\n')) >= 0) {
      const block = buffer.slice(0, idx)
      buffer = buffer.slice(idx + 2)
      let event = 'message'
      const dataLines: string[] = []
      for (const line of block.split('\n')) {
        if (line.startsWith('event:')) event = line.slice(6).trim()
        else if (line.startsWith('data:')) dataLines.push(line.slice(5).trim())
      }
      const raw = dataLines.join('\n')
      let payload: unknown = raw
      try {
        payload = raw ? JSON.parse(raw) : null
      } catch {
        payload = raw
      }
      handlers.onEvent(event, payload)
      if (event === 'done') return
    }
  }
}

export const endpoints = {
  info: () => api<InfoResponse>('/api/info'),
  login: (username: string, password: string) =>
    apiPost<{ ok: boolean; token: string; user_id: string }>('/api/auth/login', { username, password }),
  logout: () => apiPost<{ ok: boolean }>('/api/auth/logout'),

  projects: () =>
    api<{ projects: Project[]; current_project_id: string | null }>('/api/projects'),
  deleteProject: (pid: string) =>
    apiDelete<{ ok: boolean; project_id: string }>(`/api/projects/${encodeURIComponent(pid)}`),
  uploads: (pid: string) => api<{ uploads: UploadItem[] }>(`/api/projects/${encodeURIComponent(pid)}/uploads`),
  deleteUpload: (pid: string, fileId: string) =>
    apiDelete<{ ok: boolean; file_id: string }>(
      `/api/projects/${encodeURIComponent(pid)}/uploads/${encodeURIComponent(fileId)}`,
    ),
  uploadRawUrl: (pid: string, fileId: string, download = false) =>
    `/api/projects/${encodeURIComponent(pid)}/uploads/${encodeURIComponent(fileId)}/raw${download ? '?download=1' : ''}`,
  uploadText: (pid: string, fileId: string) =>
    api<{ ok: boolean; file_id: string; chars: number; truncated: boolean; content: string }>(
      `/api/projects/${encodeURIComponent(pid)}/uploads/${encodeURIComponent(fileId)}/text`,
    ),
  createProject: (name: string, spec: Record<string, unknown>) =>
    apiPost<{ project: Project }>('/api/projects', { name, spec }),
  switchProject: (project_id: string) =>
    apiPost<{ ok: boolean; project: Project; memory: string }>('/api/projects/switch', { project_id }),
  project: (pid: string) => api<{ project: Project; memory: string }>(`/api/projects/${pid}`),
  verifyProjectTask: (pid: string, task_id: string) =>
    apiPost<{ task: TaskSnapshot }>(`/api/projects/${encodeURIComponent(pid)}/task/verify`, { task_id }),
  projectTask: (pid: string) =>
    api<{ task: TaskSnapshot | null }>(`/api/projects/${encodeURIComponent(pid)}/task`),
  patchProject: (pid: string, patch: Record<string, unknown>) =>
    apiPatch<{ project: Project }>(`/api/projects/${pid}`, { patch }),
  memory: (pid: string) => api<{ project_id: string; memory: string }>(`/api/projects/${pid}/memory`),
  appendMemory: (pid: string, section: string, text: string, mode = 'append') =>
    apiPost<{ ok: boolean; memory: string }>(`/api/projects/${pid}/memory`, { section, text, mode }),
  files: (pid: string) =>
    api<{ files: Array<{ path: string; size: number; readable: boolean }> }>(`/api/projects/${pid}/files`),
  fileUrl: (pid: string, rel: string) =>
    `/api/projects/${pid}/files/${rel.split('/').map(encodeURIComponent).join('/')}`,
  deleteFile: (pid: string, rel: string) =>
    apiDelete<{ ok: boolean; path: string }>(`/api/projects/${pid}/files/${rel.split('/').map(encodeURIComponent).join('/')}`),
  extractFileText: (pid: string, rel: string) =>
    api<{ ok: boolean; path: string; kind: string; chars: number; truncated: boolean; content: string }>(
      `/api/projects/${pid}/files/${rel.split('/').map(encodeURIComponent).join('/')}?extract=1`,
    ),
  clearFiles: (pid: string) =>
    apiDelete<{ ok: boolean; removed: number }>(`/api/projects/${pid}/files`),

  settings: () =>
    api<{
      edge_mode?: 'off' | 'local' | 'hybrid'
      edge_model?: string
      provider: string
      model: string
      base_url: string
      has_api_key: boolean
      multimodal: boolean
      providers: Array<{
        id: string
        model: string
        base_url: string
        api_key_env: string
        has_api_key?: boolean
        models: Array<{ id: string; label: string }>
      }>
    }>('/api/settings'),
  updateSettings: (payload: { provider?: string; model?: string; base_url?: string; api_key?: string }) =>
    apiPost<{
      ok: boolean
      provider: string
      model: string
      base_url: string
      has_api_key: boolean
      multimodal: boolean
    }>('/api/settings', payload),
  history: () => api<{ messages: Array<Record<string, unknown>>; current_project_id: string | null }>('/api/history'),
  clearHistory: () => apiPost<{ ok: boolean }>('/api/history/clear'),

  feedback: (pid: string, status = '') =>
    api<{ project_id: string; feedback: FeedbackRecord[] }>(
      `/api/projects/${pid}/feedback${status ? `?status=${encodeURIComponent(status)}` : ''}`,
    ),
  createFeedback: (pid: string, payload: Record<string, unknown>) =>
    apiPost<{ ok: boolean; feedback: FeedbackRecord }>(`/api/projects/${pid}/feedback`, payload),
  compareFeedback: (fid: string, payload: { baseline_run_id?: string; current_run_id?: string } = {}) =>
    apiPost<{
      feedback_id: string
      sample: string
      kind: string
      expected_verdict: string
      priority: string
      baseline: Record<string, unknown> | null
      current: Record<string, unknown> | null
      changed: boolean | null
      verdict_fixed: boolean
    }>(`/api/feedback/${fid}/compare`, payload),
  updateFeedbackStatus: (fid: string, status: string, expected_revision: number) =>
    apiPost<{ feedback: FeedbackRecord }>(`/api/feedback/${fid}/status`, { status, expected_revision }),
  regression: (pid: string) =>
    api<{ project_id: string; entries: RegressionEntry[] }>(`/api/projects/${pid}/regression`),
  addRegression: (pid: string, payload: Record<string, unknown>) =>
    apiPost<{ ok: boolean; entry: RegressionEntry }>(`/api/projects/${pid}/regression`, payload),
  batchQuality: (runId: string, baseline?: string) =>
    api<BatchReport>('/api/runs/' + encodeURIComponent(runId) + '/batch-quality' +
      (baseline ? '?baseline_id=' + encodeURIComponent(baseline) : '')),
  inspectSample: (runId: string, file: string) =>
    api<SampleInspection>('/api/runs/' + encodeURIComponent(runId) + '/inspection?file=' + encodeURIComponent(file)),
  runSampleUrl: (runId: string, index: number) => `/api/runs/${runId}/samples/${index}`,
  evaluations: (runId: string) =>
    api<{ evaluations: EvaluationRecord[] }>(`/api/runs/${runId}/evaluations`),
  evaluateTruth: (runId: string, truth_path: string) =>
    apiPost<{ evaluation_id: string }>(`/api/runs/${runId}/evaluations`, { truth_path }),
  regressionEval: (runId: string) =>
    apiPost<Record<string, unknown>>(`/api/runs/${runId}/regression-eval`, {}),
  deployments: (pid: string) =>
    api<{ project_id: string; deployments: Array<Record<string, unknown>> }>(`/api/projects/${pid}/deployments`),
  deploymentCheck: (pid: string, payload: { solution_id?: string; target_env?: Record<string, unknown> }) =>
    apiPost<{
      ok: boolean
      environment: Record<string, unknown>
      target_env: Record<string, unknown>
      quality_gate: QualityGate | null
      checks: Array<{ name: string; status: string; detail: string }>
    }>(`/api/projects/${pid}/deployments/check`, payload),
  packageDeployment: (pid: string, payload: Record<string, unknown>) =>
    apiPost<Record<string, unknown>>(`/api/projects/${pid}/deployments`, { ...payload, confirm: true }),
  deployment: (deployId: string) =>
    api<{ deployment: Record<string, unknown> }>(`/api/deployments/${deployId}`),
  verifyDeployment: (deployId: string) =>
    apiPost<{ deployment: Record<string, unknown> }>(`/api/deployments/${deployId}/verify`, {}),
  acceptDeployment: (deployId: string, payload: { expected_display: string; verifier?: string; auto_verify?: boolean }) =>
    apiPost<{ deployment: Record<string, unknown> }>(`/api/deployments/${deployId}/accept`, payload),
  diagnostics: (pid: string) =>
    api<{ project_id: string; diagnostics: Array<Record<string, unknown>> }>(`/api/projects/${pid}/diagnostics`),
  collectDiagnostics: (pid: string, note: string) =>
    apiPost<{ ok: boolean; diagnostics_id: string; dir: string; zip_path: string; summary: Record<string, unknown> }>(
      `/api/projects/${pid}/diagnostics`,
      { note },
    ),
  getDiagnostics: (diagId: string) =>
    api<{ bundle: Record<string, unknown> }>(`/api/diagnostics/${diagId}`),
  confirm: (id: string, approved: boolean) => apiPost<{ ok: boolean }>('/api/confirm', { id, approved }),
  answer: (id: string, answer: string | null, skipped = false) =>
    apiPost<{ ok: boolean }>('/api/answer', { id, answer, skipped }),
  requirements: (pid: string) =>
    api<{
      project_id: string
      complete: boolean
      missing_required: string[]
      missing_optional: string[]
      latest_decision_time: string
      deadline_hint: string
      fields: Array<{ key: string; label: string; required: boolean; present: boolean; value: unknown; hint: string }>
      deadlines: Array<{ scope: string; date: string; days_left: number | null; overdue: boolean }>
      table: string
    }>(`/api/projects/${pid}/requirements`),

  solutions: (pid: string) =>
    api<{ project_id: string; solutions: Solution[] }>(`/api/solutions?project_id=${encodeURIComponent(pid)}`),
  createSolution: (project_id: string, name: string, spec: Record<string, unknown>) =>
    apiPost<{ solution: Solution }>('/api/solutions', { project_id, name, spec }),
  solution: (sid: string) => api<SolutionDetail>(`/api/solutions/${sid}`),
  solutionCompare: (pid: string) =>
    api<{ project_id: string; proposals: Array<{ solution_id: string; name: string; version: number; status: string; title: string; cost: string; risk: string; validation: string; recommended: boolean; summary: string }> }>(
      `/api/projects/${pid}/solutions-compare`,
    ),
  applySolution: (sid: string, patch: Record<string, unknown>, reason: string, expected_version: number) =>
    apiPatch<{ version: SolutionVersion }>(`/api/solutions/${sid}`, { patch, reason, expected_version }),
  solutionVersions: (sid: string) => api<{ versions: SolutionVersion[] }>(`/api/solutions/${sid}/versions`),
  solutionDiff: (sid: string, v1: number, v2: number) =>
    api<{ solution_id: string; v1: number; v2: number; changes: Array<{ path: string; old: unknown; new: unknown; kind: string }> }>(
      `/api/solutions/${sid}/diff?v1=${v1}&v2=${v2}`,
    ),
  rollbackSolution: (sid: string, version: number, expected_version: number, reason = '手动回滚') =>
    apiPost<{ version: SolutionVersion }>(`/api/solutions/${sid}/rollback`, { version, reason, expected_version }),
  previewSolution: (sid: string) => api<PreviewResponse>(`/api/solutions/${sid}/preview`),
  exportSolution: (sid: string, options: Record<string, unknown> = {}) =>
    apiPost<{ ok: boolean; solution_id: string; version: number; package_dir: string; artifacts: Artifact[]; verified_by_run: string | null }>(
      `/api/solutions/${sid}/export`,
      { options },
    ),

  runs: (pid: string, limit = 30) =>
    api<{ project_id: string; runs: RunRecord[] }>(`/api/projects/${pid}/runs?limit=${limit}`),
  run: (runId: string) => api<{ run: RunRecord }>(`/api/runs/${runId}`),
  visionRun: (
    pid: string,
    payload: {
      model_id: string
      images: string[]
      params?: Record<string, unknown>
      solution_id?: string
      solution_version?: number
      device?: string
      seed?: number
    },
  ) =>
    apiPost<{ ok: boolean; run_id: string; run: RunRecord }>(`/api/projects/${pid}/vision/run`, {
      ...payload,
      confirm: true,
    }),

  models: () =>
    api<{ models: Array<{ id: string; name: string; framework: string; version: string; available: boolean; model_hash: string; path: string; labels: string[]; input_spec: Record<string, unknown> }> }>(
      '/api/models',
    ),
  upsertModel: (payload: Record<string, unknown>) =>
    apiPost<{ ok: boolean; model: Record<string, unknown> }>('/api/models', payload),
  deleteModel: (modelId: string) => apiDelete<{ ok: boolean }>(`/api/models/${encodeURIComponent(modelId)}`),
  training: (pid: string) => api<TrainingHistory>(`/api/projects/${pid}/training`),
  importDataset: (pid: string, manifest: string) =>
    apiPost<{ dataset: { id: string } }>(`/api/projects/${pid}/training/import`, { confirm: true, manifest }),
  trainDataset: (pid: string, dataset_id: string, backend?: string, epochs?: number) =>
    apiPost<{ job: Job }>(`/api/projects/${pid}/training/start`, { confirm: true, dataset_id, backend, epochs }),
  registerTraining: (pid: string, training_id: string) =>
    apiPost<{ model_id: string }>(`/api/projects/${pid}/training/register`, { confirm: true, training_id }),
  experiments: (sid: string) =>
    api<{ experiments: Experiment[]; active: Job | null; review: ExperimentReview; joint_review: Job | null; local_review: boolean; review_route: ReviewRoute | null }>(`/api/solutions/${sid}/experiments`),
  startRoutedReview: (sid: string, evidence_id: string, route_id: string, approve_primary: boolean) =>
    apiPost<{ job: Job }>(`/api/solutions/${sid}/joint-review`, { confirm: true, evidence_id, route_id, approve_primary }),
  startJointReview: (sid: string, evidence_id: string, use_model = false, cross_review?: boolean) =>
    apiPost<{ job: Job }>(`/api/solutions/${sid}/joint-review`, { confirm: true, evidence_id, use_model, cross_review }),
  startAdaptive: (sid: string, version: number, context_id: string, evidence_id: string, adaptive_budget: number, goal?: RegressionGoal) =>
    apiPost<{ job: Job }>(`/api/solutions/${sid}/experiments`, { confirm: true, version, context_id, evidence_id, adaptive_budget, goal }),
  startExperiment: (sid: string, version: number, candidates?: unknown[], context_id?: string, baseline_only?: boolean, experience_id?: string) =>
    apiPost<{ job: Job }>(`/api/solutions/${sid}/experiments`, { confirm: true, version, candidates, context_id, baseline_only, experience_id }),
  saveExperience: (sid: string, experience_id: string) =>
    apiPost<{ experience: Experience }>(`/api/solutions/${sid}/experiences`, { experience_id, confirm: true }),
  adoptExperiment: (sid: string, eid: string) =>
    apiPost<{ version: SolutionVersion }>(`/api/solutions/${sid}/experiments/${eid}/adopt`, { confirm: true }),
  experimentJob: (id: string) => api<{ job: Job }>(`/api/jobs/${id}`),
  jobs: (limit = 30, pid?: string | null) =>
    api<{ jobs: Job[] }>(`/api/jobs?limit=${limit}${pid ? '&project_id=' + encodeURIComponent(pid) : ''}`),
  cancelJob: (jobId: string) => apiPost<{ ok: boolean; cancelled: boolean; job: Job }>(`/api/jobs/${jobId}/cancel`),

  cameras: () => api<{ cameras: CameraInfo[] }>('/api/cameras'),
  cameraStatus: (cid: string) => api<{ status: Record<string, unknown> }>(`/api/cameras/${cid}/status`),
  captureCamera: (
    cid: string,
    payload: { project_id: string; count: number; model_id?: string; params?: Record<string, unknown> },
  ) =>
    apiPost<{ ok: boolean; acquisition_id: string; files: string[]; run_id: string | null }>(
      `/api/cameras/${cid}/capture`,
      { ...payload, confirm: true },
    ),
  acquisitions: (pid: string, limit = 20) =>
    api<{ acquisitions: Array<Record<string, unknown>> }>(`/api/projects/${pid}/acquisitions?limit=${limit}`),

  plcs: () => api<{ plcs: PLCInfo[] }>('/api/plcs'),
  plcStatus: (plcId: string) => api<{ status: Record<string, unknown> }>(`/api/plcs/${plcId}/status`),
  runPlcCycle: (
    plcId: string,
    payload: {
      project_id: string
      camera_id: string
      model_id: string
      cycles: number
      frames_per_trigger?: number
      timeout?: number
      auto_reject?: boolean
      solution_id?: string
      vision_params?: Record<string, unknown>
    },
  ) =>
    apiPost<{
      ok: boolean
      plc_id: string
      camera_id: string
      snapshot_id: string
      cycles: Array<{ cycle_id: string; status: string; verdict: string; ng_count: number; run_id: string; reject: boolean; signals: Record<string, unknown> }>
      total: number
      ng: number
    }>(`/api/plcs/${plcId}/cycle`, { ...payload, confirm: true }),
  cycles: (pid: string, limit = 50) =>
    api<{ cycles: CycleRecord[] }>(`/api/projects/${pid}/cycles?limit=${limit}`),
  deviceSnapshots: () =>
    api<{ snapshots: Array<{ snapshot_id: string; captured_at: string; providers: string[] }> }>('/api/devices/snapshots'),
  createDeviceSnapshot: (project_id: string) =>
    apiPost<{ snapshot_id: string; captured_at: string; states: Record<string, unknown> }>('/api/devices/snapshot', { project_id }),
  restoreDeviceSnapshot: (snapshot_id: string, project_id: string) =>
    apiPost<{ ok: boolean; snapshot_id: string; restored: string[] }>('/api/devices/restore', { snapshot_id, project_id, confirm: true }),

  searchStatus: () => api<SearchServiceStatus>('/api/mcp/search/status'),
  mcpServers: () => api<{ servers: MCPServerInfo[]; service?: SearchServiceStatus }>('/api/mcp'),
  saveMcpServer: (payload: Record<string, unknown>) => apiPost<{ server: MCPServerInfo }>('/api/mcp', payload),
  testMcpServer: (sid: string) =>
    apiPost<{ ok: boolean; tool_count?: number; tools?: string[]; error?: string }>(`/api/mcp/${sid}/test`),
  deleteMcpServer: (sid: string) => apiDelete<{ ok: boolean }>(`/api/mcp/${sid}`),

  searchSessions: (pid: string, query: string) =>
    apiPost<{ hits: SessionHit[] }>('/api/sessions/search', { project_id: pid, query }),
  readSessionMessage: (pid: string, sid: string, number: number, offset: number) =>
    apiPost<{ text: string; next_offset: number | null }>(`/api/sessions/${encodeURIComponent(sid)}/read`,
      { project_id: pid, number, offset }),
  sessions: (pid: string) =>
    api<{ sessions: SessionSummary[] }>(`/api/sessions?project_id=${encodeURIComponent(pid)}`),
  saveSession: (pid: string, name: string) =>
    apiPost<{ session: SessionSummary }>('/api/sessions', { project_id: pid, name }),
  loadSession: (sid: string, pid: string) =>
    apiPost<{ ok: boolean; messages: Array<Record<string, unknown>> }>(`/api/sessions/${sid}/load`, { project_id: pid }),
  deleteSession: (sid: string, pid: string) =>
    apiDelete<{ ok: boolean }>(`/api/sessions/${sid}?project_id=${encodeURIComponent(pid)}`),

  knowledge: (pid: string) =>
    api<{ global_docs: number; project_docs: number; model: string; documents: Array<{ scope: string; name: string; size: number; modified: string }> }>(
      `/api/knowledge?project_id=${encodeURIComponent(pid)}`,
    ),
  addKnowledge: (payload: { name: string; content: string; scope: 'project' | 'global'; project_id?: string; overwrite?: boolean }) =>
    apiPost<{ ok: boolean; scope: string; name: string; chunks: number }>('/api/knowledge', payload),
  deleteKnowledge: (scope: string, name: string, pid: string) =>
    apiDelete<{ ok: boolean; name: string }>(
      `/api/knowledge?scope=${encodeURIComponent(scope)}&name=${encodeURIComponent(name)}&project_id=${encodeURIComponent(pid)}`,
    ),
  skills: (pid: string) =>
    api<{
      project_id: string | null
      builtin_count: number
      global_count: number
      project_count: number
      skills: Array<{
        name: string
        description: string
        scope: 'builtin' | 'global' | 'project'
        file: string
        size: number
        modified: string
        readonly: boolean
      }>
    }>(`/api/skills?project_id=${encodeURIComponent(pid)}`),
  getSkill: (name: string, scope: string, pid: string) =>
    api<{ name: string; description: string; scope: string; file: string; content: string; readonly: boolean }>(
      `/api/skills/${encodeURIComponent(name)}?scope=${encodeURIComponent(scope)}&project_id=${encodeURIComponent(pid)}`,
    ),
  addSkill: (payload: {
    name: string
    content: string
    description?: string
    scope: 'global' | 'project'
    project_id?: string
    overwrite?: boolean
  }) =>
    apiPost<{ ok: boolean; name: string; description: string; scope: string; file: string; size: number }>('/api/skills', payload),
  deleteSkill: (scope: string, name: string, pid: string) =>
    apiDelete<{ ok: boolean; name: string; scope: string }>(
      `/api/skills?scope=${encodeURIComponent(scope)}&name=${encodeURIComponent(name)}&project_id=${encodeURIComponent(pid)}`,
    ),
  searchKnowledge: (query: string, pid: string, top_k = 4) =>
    apiPost<{ query: string; hits: Array<{ scope: string; section: string; text: string; score: number; bm25: number; vector: number }> }>(
      '/api/knowledge/search',
      { query, project_id: pid, top_k },
    ),

  audit: (days = 7, limit = 100) => api<{ items: AuditItem[] }>(`/api/audit?days=${days}&limit=${limit}`),
  usage: (days = 7) =>
    api<{ summary: Record<string, unknown>; today?: UsageToday; budget?: BudgetSnapshot }>(`/api/usage?days=${days}`),
}

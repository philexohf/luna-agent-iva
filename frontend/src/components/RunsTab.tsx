import { useCallback, useEffect, useState } from 'react'
import { Button, Image, Input, Modal, Progress, Table, Tag, message } from 'antd'
import { endpoints } from '../api/endpoints'
import { BatchQuality } from './BatchQuality'
import type { EvaluationRecord, Job, JobEvidence, RunRecord, TaskSnapshot } from '../api/types'

interface Props {
  projectId: string | null
  active: boolean
  refreshTick: number
  onUnauthorized: () => void
}

const jobColor: Record<string, string> = { queued: 'default', running: 'blue', succeeded: 'green', failed: 'red', cancelled: 'orange' }
const taskColor: Record<string, string> = {
  running: 'blue', waiting_job: 'blue', cancelled: 'default', finished: 'green',
  job_blocked: 'red', uncertain: 'red', evidence_invalid: 'red', incompatible: 'red',
}
const isRunning = (task: TaskSnapshot) => (task.status_code ?? task.state) === 'running'
const VERIFIABLE_KINDS = new Set(['vision_run', 'experiment', 'training', 'joint_review'])
const limitText = (limit?: number, unit = '') => (limit && limit > 0 ? `${limit}${unit}` : '不限制')

const percent = (n: number | null) => n === null ? '—' : (100 * n).toFixed(1) + '%'

function Evaluations({ id, onError }: { id: string; onError: (e: unknown) => void }) {
  const [rows, setRows] = useState<EvaluationRecord[]>([])
  const [path, setPath] = useState('')
  const [busy, setBusy] = useState(false)
  const [revision, setRevision] = useState(0)

  useEffect(() => {
    let active = true
    endpoints.evaluations(id).then(data => {
      if (active) setRows(data.evaluations)
    }).catch(e => { if (active) onError(e) })
    return () => { active = false }
  }, [id, revision, onError])

  async function evaluate(regression: boolean) {
    setBusy(true)
    try {
      if (regression) {
        const result = await endpoints.regressionEval(id)
        if (!result.labeled) return message.info(String(result.note))
      } else {
        await endpoints.evaluateTruth(id, path.trim())
      }
      setRevision(n => n + 1)
    } catch (e) {
      onError(e)
    } finally {
      setBusy(false)
    }
  }

  return (
    <section style={{ marginBlock: 16 }}>
      <strong>质量评估</strong>
      <div style={{ display: 'flex', gap: 8, marginBlock: 8 }}>
        <Input placeholder="工作区真值文件，如 labels.json" value={path} onChange={e => setPath(e.target.value)} />
        <Button disabled={busy || !path.trim()} onClick={() => evaluate(false)}>按真值评估</Button>
        <Button disabled={busy} onClick={() => evaluate(true)}>评估回归集</Button>
      </div>
      {rows.map(({ id, source, truth_path, created_at, truth_hash, metrics: m }) => (
        <details key={id}>
          <summary style={{ cursor: 'pointer' }}>
            {created_at.slice(0, 19).replace('T', ' ')} · {source === 'truth' ? truth_path : '回归集'}
            {' · '}覆盖 {percent(m.coverage)} · 准确率 {percent(m.accuracy)} · 误检 {percent(m.false_positive_rate)} · 漏检 {percent(m.false_negative_rate)}
          </summary>
          <div title={truth_hash}>真值 {truth_hash.slice(0, 12)} · 匹配 {m.matched} · 未匹配 {m.unmatched_truth}</div>
          {m.stale.length > 0 && <div>图片已变化或缺少哈希，需重新标注：{m.stale.join('、')}</div>}
          {m.mismatches.map(x => <div key={x.file}>{x.file} · 期望 {x.expected} · 实测 {x.actual}</div>)}
        </details>
      ))}
    </section>
  )
}

export function RunsTab({ projectId, active, refreshTick, onUnauthorized }: Props) {
  const [runs, setRuns] = useState<RunRecord[]>([])
  const [jobs, setJobs] = useState<Job[]>([])
  const [task, setTask] = useState<TaskSnapshot | null>(null)
  const [detail, setDetail] = useState<RunRecord | null>(null)

  const handleErr = useCallback((e: unknown) => {
    const err = e as Error & { status?: number }
    if (err.status === 401) onUnauthorized()
    else message.error(err.message || '操作失败')
  }, [onUnauthorized])

  const [taskError, setTaskError] = useState('')
  const [jobsError, setJobsError] = useState('')
  const [retry, setRetry] = useState(0)

  useEffect(() => {
    if (!active || !projectId) return
    let disposed = false
    endpoints.runs(projectId, 30).then(data => {
      if (!disposed) setRuns(data.runs)
    }).catch(e => { if (!disposed) handleErr(e) })
    return () => { disposed = true }
  }, [active, projectId, handleErr, refreshTick])

  useEffect(() => {
    if (!active) return
    let disposed = false

    function poll<T>(fetchData: () => Promise<T>, update: (data: T) => void,
                     showError: (text: string) => void, label: string) {
      let timer: ReturnType<typeof setTimeout> | undefined
      async function tick() {
        try {
          const data = await fetchData()
          if (disposed) return
          update(data)
          showError('')
        } catch (e) {
          if (disposed) return
          const err = e as Error & { status?: number }
          if (err.status === 401) return onUnauthorized()
          if (err.status === 404) {
            showError(err.message === 'Not Found'
              ? label + '接口不可用，请检查后端是否已更新并重启。'
              : err.message || label + '不存在。')
            return
          }
          showError(label + '加载失败，正在重试。')
        }
        timer = setTimeout(tick, 4000)
      }
      void tick()
      return () => clearTimeout(timer)
    }

    let checked = ''
    const stopJobs = poll(() => endpoints.jobs(30, projectId), data => setJobs(data.jobs), setJobsError, '后台任务')

    async function loadTask(pid: string) {
      const data = await endpoints.projectTask(pid)
      const current = data.task
      if (disposed || !current || isRunning(current)) return data
      // Hashing images or weights on every poll would be costly. Refresh on entry,
      // explicit retry, or when another linked job finishes.
      const linked = Object.entries(current.job_states ?? {})
        .filter(([, status]) => status === 'succeeded')
        .map(([id]) => id).sort()
      const key = JSON.stringify([current.id, linked])
      if (linked.length && checked !== key) {
        const verified = await endpoints.verifyProjectTask(pid, current.id)
        checked = key
        return verified
      }
      return data
    }

    const stopTask = projectId
      ? poll(() => loadTask(projectId), data => setTask(data.task), setTaskError, '工程任务')
      : null
    return () => {
      disposed = true
      stopJobs()
      stopTask?.()
    }
  }, [active, projectId, onUnauthorized, refreshTick, retry])

  const warning = (text: string) => (
    <div role="status" className="muted">
      {text}<Button size="small" type="link" onClick={() => setRetry(n => n + 1)}>重试</Button>
    </div>
  )

  const evidenceOf = (job: Job): JobEvidence | undefined => taskError ? undefined : task?.job_evidence?.[job.id]

  const cancelJob = async (job: Job) => {
    try {
      const result = await endpoints.cancelJob(job.id)
      message.info(result.cancelled ? '已请求取消任务' : '任务已结束、已请求取消或正在保存结果')
      setRetry(n => n + 1)
    } catch (e) {
      handleErr(e)
    }
  }

  return (
    <div>
      <div className="panel-head">
        <h2 style={{ margin: 0 }}>运行与任务</h2>
      </div>

      <h3>当前工程任务</h3>
      {taskError ? warning(taskError) : task ? (
        <div className="card" style={{ marginBottom: 10, fontSize: 12 }}>
          <div style={{ display: 'flex', gap: 6, alignItems: 'center', flexWrap: 'wrap' }}>
            <Tag color={taskColor[task.status_code ?? task.state] ?? 'orange'}>{task.status_label ?? task.state}</Tag>
            <span className="mono">{task.id}</span>
            {!task.status_code && task.state === 'paused' && task.pause_reason && <Tag color="orange">暂停：{task.pause_reason}</Tag>}
            {task.decision_id && <span className="muted">最近决策 {task.decision_id}</span>}
          </div>
          {task.next_action && <div className="muted" style={{ marginTop: 6 }}>{task.next_action}</div>}
          <div className="kv" style={{ marginTop: 6 }}>
            <span className="k">累计轮次</span><span>{task.rounds ?? 0}</span>
            {task.segment_rounds != null && <>
              <span className="k">本段轮次</span><span>{task.segment_rounds} / {task.limit ?? '-'}</span>
            </>}
            <span className="k">最近成功</span><span>{task.last_success ? `第 ${task.last_success_round ?? '-'} 轮 ${task.last_success}` : '无'}</span>
          </div>
          {task.task_budget && (
            <div className="kv" style={{ marginTop: 6 }}>
              <span className="k">任务请求预算</span>
              <span>{task.task_budget.used.requests} / {limitText(task.task_budget.limits.max_requests, ' 次')}</span>
              <span className="k">任务 Token 预算</span>
              <span>{task.task_budget.used.total_tokens} / {limitText(task.task_budget.limits.max_tokens)}</span>
              <span className="k">任务工具预算</span>
              <span>{task.task_budget.used.tool_calls} / {limitText(task.task_budget.limits.max_tool_calls, ' 次')}</span>
              <span className="k">任务时长预算</span>
              <span>{task.task_budget.used.elapsed_seconds}s / {limitText(task.task_budget.limits.max_seconds, 's')}</span>
              <span className="k">任务费用预算</span>
              <span>{task.task_budget.used.estimated_cost} / {limitText(task.task_budget.limits.max_cost)}</span>
              {task.task_budget.remaining && (
                <>
                  <span className="k">剩余请求</span>
                  <span>{task.task_budget.remaining.requests ?? '不限制'}</span>
                  <span className="k">剩余 Token</span>
                  <span>{task.task_budget.remaining.tokens ?? '不限制'}</span>
                </>
              )}
              {task.state !== 'finished' && task.state !== 'cancelled' && task.task_budget.blocked_reason && (
                <>
                  <span className="k">预算状态</span>
                  <span style={{ color: '#f39c12' }}>{task.task_budget.blocked_reason}</span>
                </>
              )}
            </div>
          )}
          {task.failures && Object.keys(task.failures).length > 0 && (
            <div className="muted" style={{ marginTop: 6 }}>
              待处理：{Object.entries(task.failures).map(([key, value]) => `${key}（${value}）`).join('；')}
            </div>
          )}
        </div>
      ) : <div className="muted">暂无任务检查点</div>}

      <h3>后台任务（{jobs.length}）</h3>
      {!taskError && task && Object.values(task.job_states ?? {}).includes('succeeded') && (
        <Button size="small" disabled={isRunning(task)} onClick={() => setRetry(n => n + 1)}>
          重新核验证据
        </Button>
      )}
      <div className="sol-list">
        {jobsError && warning(jobsError)}
        {!jobsError && jobs.length === 0 && <div className="muted">暂无后台任务</div>}
        {jobs.slice(0, 10).map((j) => {
          const evidence = evidenceOf(j)
          const linked = task?.job_states?.[j.id] !== undefined
          const label = taskError ? '核验状态不可用'
            : evidence?.legacy || evidence?.status_only ? '仅核对作业状态'
            : evidence?.verified === true ? '证据已核验'
            : evidence?.verified === false ? '证据失效或无法核验'
            : linked ? '待核验' : '未关联当前工程任务'
          return (
            <div key={j.id} className="sol-item" style={{ cursor: 'default', alignItems: 'center' }}>
              <div style={{ flex: 1, minWidth: 0 }}>
                <div className="mono" style={{ fontSize: 11, overflow: 'hidden', textOverflow: 'ellipsis' }}>{j.id} · {j.kind}</div>
                <div style={{ marginTop: 3 }}>
                  <Tag color={jobColor[j.status] || 'default'}>{j.status}</Tag>
                  {VERIFIABLE_KINDS.has(j.kind) && j.status === 'succeeded' && (
                    <Tag color={evidence?.verified && !evidence.legacy && !evidence.status_only ? 'green' : evidence?.verified === false ? 'red' : 'default'}>
                      {label}
                    </Tag>
                  )}
                  {j.status === 'running' && <Progress percent={Math.round((j.progress || 0) * 100)} size="small" style={{ width: 120, display: 'inline-block', marginLeft: 4 }} />}
                  {(j.error || j.finalizing || j.cancel_requested) && <span className="muted">{j.error || j.message}</span>}
                  {evidence?.verified === false && <span className="muted">证据核验失败，请核对运行记录与样本</span>}
                </div>
              </div>
              {(j.status === 'queued' || j.status === 'running') && (
                <Button size="small" danger disabled={j.cancel_requested || j.finalizing} onClick={() => void cancelJob(j)}>取消</Button>
              )}
            </div>
          )
        })}
      </div>

      <h3>执行记录（{runs.length}）</h3>
      <Table
        size="small"
        pagination={{ pageSize: 8, hideOnSinglePage: true }}
        rowKey="id"
        dataSource={runs}
        onRow={(r) => ({ onClick: () => setDetail(r), style: { cursor: 'pointer' } })}
        columns={[
          { title: 'run_id', dataIndex: 'id', ellipsis: true },
          {
            title: '状态',
            dataIndex: 'status',
            width: 90,
            render: (v: string) => <Tag color={v === 'succeeded' ? 'green' : v === 'failed' ? 'red' : 'default'}>{v}</Tag>,
          },
          {
            title: 'NG / 总数',
            width: 90,
            render: (_: unknown, r: RunRecord) => `${(r.metrics?.ng as number) ?? '?'}/${(r.metrics?.total as number) ?? '?'}`,
          },
          { title: '模型', dataIndex: 'model_id', ellipsis: true },
        ]}
      />

      <Modal open={!!detail} title={`执行记录 ${detail?.id || ''}`} footer={null} onCancel={() => setDetail(null)} width={760}>
        {detail && (
          <div>
            <div className="kv" style={{ marginBottom: 10 }}>
              <span className="k">状态</span><span>{detail.status}</span>
              <span className="k">指标</span><span className="mono">{JSON.stringify(detail.metrics)}</span>
              <span className="k">模型 / 哈希</span><span className="mono">{detail.model_id} · {detail.model_hash.slice(0, 12)}…</span>
              <span className="k">输入哈希</span><span className="mono">{detail.input_hash.slice(0, 16)}…</span>
              <span className="k">绑定方案</span><span>{detail.solution_id ? `${detail.solution_id} v${detail.solution_version}` : '—'}</span>
              <span className="k">spec_hash</span><span className="mono">{detail.spec_hash}</span>
              {detail.error && (<><span className="k">错误</span><span style={{ color: '#f87171' }}>{detail.error}</span></>)}
            </div>
            {detail.status === 'succeeded' &&
              <BatchQuality key={detail.id} current={detail} runs={runs} onError={handleErr} />}
            <Table
              size="small"
              pagination={false}
              rowKey="file"
              dataSource={detail.results}
              columns={[
                { title: '文件', dataIndex: 'file', ellipsis: true },
                { title: '判定', dataIndex: 'verdict', width: 70, render: (v: string) => <Tag color={v === 'NG' ? 'red' : 'green'}>{v}</Tag> },
                { title: '分数', dataIndex: 'score', width: 70 },
                { title: '缺陷数', width: 70, render: (_: unknown, r: RunRecord['results'][number]) => (r.defects || []).length },
              ]}
            />
            {detail.status === 'succeeded' && <Evaluations key={detail.id} id={detail.id} onError={handleErr} />}
            {projectId && detail.results.length > 0 && (
              <div className="thumb-grid" style={{ marginTop: 10 }}>
                <Image.PreviewGroup>
                  {detail.results.slice(0, 12).map((r, i) => (
                    <div key={r.file} className="thumb-card">
                      <Image alt="原始样本不可用" src={endpoints.runSampleUrl(detail.id, i)} height={110} style={{ objectFit: 'cover' }} />
                      <div className="cap">{r.file.split('/').pop()}</div>
                    </div>
                  ))}
                </Image.PreviewGroup>
              </div>
            )}
          </div>
        )}
      </Modal>
    </div>
  )
}

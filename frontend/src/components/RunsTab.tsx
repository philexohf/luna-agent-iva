import { useCallback, useEffect, useState } from 'react'
import { Button, Image, Input, Modal, Progress, Table, Tag, message } from 'antd'
import { endpoints } from '../api/endpoints'
import { BatchQuality } from './BatchQuality'
import type { EvaluationRecord, Job, RunRecord } from '../api/types'

interface Props {
  projectId: string | null
  refreshTick: number
  onUnauthorized: () => void
}

const jobColor: Record<string, string> = { queued: 'default', running: 'blue', succeeded: 'green', failed: 'red', cancelled: 'orange' }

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

export function RunsTab({ projectId, refreshTick, onUnauthorized }: Props) {
  const [runs, setRuns] = useState<RunRecord[]>([])
  const [jobs, setJobs] = useState<Job[]>([])
  const [detail, setDetail] = useState<RunRecord | null>(null)

  const handleErr = useCallback((e: unknown) => {
    const err = e as Error & { status?: number }
    if (err.status === 401) onUnauthorized()
    else message.error(err.message || '操作失败')
  }, [onUnauthorized])

  const loadRuns = useCallback(async () => {
    if (!projectId) {
      setRuns([])
      return
    }
    try {
      const data = await endpoints.runs(projectId, 30)
      setRuns(data.runs)
    } catch (e) {
      handleErr(e)
    }
  }, [projectId, handleErr])

  const loadJobs = useCallback(async () => {
    try {
      const data = await endpoints.jobs(30)
      setJobs(data.jobs)
    } catch (e) {
      handleErr(e)
    }
  }, [handleErr])

  useEffect(() => {
    void loadRuns()
    void loadJobs()
  }, [loadRuns, loadJobs, refreshTick])

  useEffect(() => {
    const timer = setInterval(() => {
      void loadJobs()
    }, 4000)
    return () => clearInterval(timer)
  }, [loadJobs])

  const cancelJob = async (job: Job) => {
    try {
      const result = await endpoints.cancelJob(job.id)
      message.info(result.cancelled ? '已请求取消任务' : '任务已结束、已请求取消或正在保存结果')
      await loadJobs()
    } catch (e) {
      handleErr(e)
    }
  }

  return (
    <div>
      <div className="panel-head">
        <h2 style={{ margin: 0 }}>运行与任务</h2>
      </div>

      <h3>后台任务（{jobs.length}）</h3>
      <div className="sol-list">
        {jobs.length === 0 && <div className="muted">暂无后台任务</div>}
        {jobs.slice(0, 10).map((j) => (
          <div key={j.id} className="sol-item" style={{ cursor: 'default', alignItems: 'center' }}>
            <div style={{ flex: 1, minWidth: 0 }}>
              <div className="mono" style={{ fontSize: 11, overflow: 'hidden', textOverflow: 'ellipsis' }}>{j.id} · {j.kind}</div>
              <div style={{ marginTop: 3 }}>
                <Tag color={jobColor[j.status] || 'default'}>{j.status}</Tag>
                {j.status === 'running' && <Progress percent={Math.round((j.progress || 0) * 100)} size="small" style={{ width: 120, display: 'inline-block', marginLeft: 4 }} />}
                {(j.error || j.finalizing || j.cancel_requested) && <span className="muted">{j.error || j.message}</span>}
              </div>
            </div>
            {(j.status === 'queued' || j.status === 'running') && (
              <Button size="small" danger disabled={j.cancel_requested || j.finalizing} onClick={() => void cancelJob(j)}>取消</Button>
            )}
          </div>
        ))}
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

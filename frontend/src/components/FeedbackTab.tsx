import { useCallback, useEffect, useState } from 'react'
import { Button, Input, Modal, Tag, message } from 'antd'
import { endpoints } from '../api/endpoints'
import type { FeedbackRecord, RegressionEntry, RunRecord } from '../api/types'

interface Props {
  projectId: string | null
  refreshTick: number
  onRefresh: () => void
  onUnauthorized: () => void
}

const kindLabel: Record<string, string> = { false_positive: '误判 FP', false_negative: '漏判 FN', other: '其他' }

export function FeedbackTab({ projectId, refreshTick, onRefresh, onUnauthorized }: Props) {
  const [feedback, setFeedback] = useState<FeedbackRecord[]>([])
  const [regression, setRegression] = useState<RegressionEntry[]>([])
  const [files, setFiles] = useState<Array<{ path: string; readable: boolean }>>([])
  const [runs, setRuns] = useState<RunRecord[]>([])
  const [createOpen, setCreateOpen] = useState(false)
  const [form, setForm] = useState({ kind: 'false_positive', sample: '', expected_verdict: 'OK', priority: 'medium', expected: '', note: '' })
  const [compareResult, setCompareResult] = useState<Record<string, unknown> | null>(null)
  const [evalRunId, setEvalRunId] = useState('')
  const [evalResult, setEvalResult] = useState<Record<string, unknown> | null>(null)

  const handleErr = useCallback((e: unknown) => {
    const err = e as Error & { status?: number }
    if (err.status === 401) onUnauthorized()
    else message.error(err.message || '操作失败')
  }, [onUnauthorized])

  const load = useCallback(async () => {
    if (!projectId) {
      setFeedback([])
      setRegression([])
      setFiles([])
      setRuns([])
      return
    }
    try {
      const [fb, reg, fileData, runData] = await Promise.all([
        endpoints.feedback(projectId),
        endpoints.regression(projectId),
        endpoints.files(projectId),
        endpoints.runs(projectId, 20),
      ])
      setFeedback(fb.feedback)
      setRegression(reg.entries)
      setFiles(fileData.files.filter((f) => f.readable))
      setRuns(runData.runs)
      if (runData.runs[0]) setEvalRunId((prev) => prev || runData.runs[0].id)
    } catch (e) {
      handleErr(e)
    }
  }, [projectId, handleErr])

  useEffect(() => {
    void load()
  }, [load, refreshTick])

  const createFeedback = async () => {
    if (!projectId) return message.warning('请先打开项目')
    if (!form.sample.trim()) return message.warning('请选择/填写样本路径')
    try {
      await endpoints.createFeedback(projectId, {
        kind: form.kind,
        sample: form.sample.trim(),
        expected_verdict: form.expected_verdict,
        priority: form.priority,
        expected: form.expected,
        note: form.note,
      })
      message.success('反馈工单已创建并自动关联 run')
      setCreateOpen(false)
      setForm({ kind: 'false_positive', sample: '', expected_verdict: 'OK', priority: 'medium', expected: '', note: '' })
      await load()
      onRefresh()
    } catch (e) {
      handleErr(e)
    }
  }

  const compare = async (fb: FeedbackRecord) => {
    try {
      const data = await endpoints.compareFeedback(fb.id)
      setCompareResult(data as unknown as Record<string, unknown>)
    } catch (e) {
      handleErr(e)
    }
  }

  const addToRegression = async (fb: FeedbackRecord) => {
    if (!projectId) return
    try {
      await endpoints.addRegression(projectId, {
        sample: fb.sample,
        expected_verdict: fb.expected_verdict,
        feedback_id: fb.id,
        note: fb.expected || fb.note,
      })
      message.success('已加入回归集')
      await load()
    } catch (e) {
      handleErr(e)
    }
  }

  const setStatus = async (fb: FeedbackRecord, status: string) => {
    try {
      await endpoints.updateFeedbackStatus(fb.id, status, fb.revision ?? 0)
      await load()
    } catch (e) {
      handleErr(e)
      if ((e as { status?: number }).status === 409) await load()
    }
  }

  const evaluate = async () => {
    if (!evalRunId) return message.warning('请选择 run')
    try {
      setEvalResult(await endpoints.regressionEval(evalRunId))
    } catch (e) {
      handleErr(e)
    }
  }

  return (
    <div>
      <div className="panel-head">
        <h2 style={{ margin: 0 }}>反馈回归</h2>
        <div style={{ display: 'flex', gap: 6 }}>
          <Button size="small" type="primary" onClick={() => setCreateOpen(true)} disabled={!projectId}>新建反馈</Button>
        </div>
      </div>

      <h3>反馈工单（{feedback.length}）</h3>
      <div className="sol-list">
        {feedback.length === 0 && <div className="muted">暂无反馈工单</div>}
        {feedback.map((fb) => (
          <div key={fb.id} className="sol-item" style={{ cursor: 'default', alignItems: 'flex-start' }}>
            <div style={{ flex: 1, minWidth: 0 }}>
              <div>
                <Tag color={fb.kind === 'false_positive' ? 'orange' : 'red'}>{kindLabel[fb.kind] || fb.kind}</Tag>
                <Tag color={fb.priority === 'high' ? 'red' : fb.priority === 'medium' ? 'blue' : 'default'}>{fb.priority}</Tag>
                <Tag color={fb.status === 'closed' ? 'default' : fb.status === 'verified' ? 'green' : 'orange'}>{fb.status}</Tag>
              </div>
              <div className="mono" style={{ fontSize: 11, marginTop: 3 }}>{fb.sample}</div>
              <div className="muted" style={{ fontSize: 11 }}>
                期望 {fb.expected_verdict} / 实际 {fb.actual_verdict}
                {fb.current_run_id ? ` · run ${fb.current_run_id}` : ''}
                {fb.baseline_run_id ? ` · 基线 ${fb.baseline_run_id}` : ''}
              </div>
            </div>
            <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
              <Button size="small" onClick={() => void compare(fb)}>对比</Button>
              <Button size="small" onClick={() => void addToRegression(fb)}>加入回归集</Button>
              {fb.status === 'open' && <Button size="small" onClick={() => void setStatus(fb, 'verified')}>标记已修复</Button>}
            </div>
          </div>
        ))}
      </div>

      <h3>回归集（{regression.length}）</h3>
      <div className="sol-list">
        {regression.length === 0 && <div className="muted">回归集为空；可将反馈样本加入回归集</div>}
        {regression.map((r) => (
          <div key={r.sample} className="sol-item" style={{ cursor: 'default' }}>
            <span className="mono" style={{ fontSize: 11, overflow: 'hidden', textOverflow: 'ellipsis' }}>{r.sample}</span>
            <Tag color={r.expected_verdict === 'NG' ? 'red' : 'green'}>{r.expected_verdict}</Tag>
          </div>
        ))}
      </div>
      <div style={{ display: 'flex', gap: 6, marginTop: 6 }}>
        <select
          value={evalRunId}
          onChange={(e) => setEvalRunId(e.target.value)}
          style={{ flex: 1, padding: 5, background: '#11151f', color: '#e6e9f0', border: '1px solid #2a3142', borderRadius: 6 }}
        >
          {runs.map((r) => (
            <option key={r.id} value={r.id}>{r.id} · {r.model_id}</option>
          ))}
        </select>
        <Button size="small" onClick={() => void evaluate()} disabled={!evalRunId || regression.length === 0}>回归评测</Button>
      </div>
      {evalResult && (
        <div className="card" style={{ marginTop: 6 }}>
          <div className="stat-row">
            <div className="stat"><b>{String(evalResult.accuracy ?? '—')}</b>accuracy</div>
            <div className="stat"><b>{String(evalResult.precision ?? '—')}</b>precision</div>
            <div className="stat"><b>{String(evalResult.recall ?? '—')}</b>recall</div>
          </div>
          <pre className="code" style={{ maxHeight: 160 }}>{JSON.stringify(evalResult, null, 2)}</pre>
        </div>
      )}

      <Modal open={createOpen} title="新建效果反馈" okText="创建" onOk={() => void createFeedback()} onCancel={() => setCreateOpen(false)} width={580}>
        <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
          <div style={{ display: 'flex', gap: 8 }}>
            <select value={form.kind} onChange={(e) => setForm({ ...form, kind: e.target.value })} style={{ flex: 1, padding: 6, background: '#11151f', color: '#e6e9f0', border: '1px solid #2a3142', borderRadius: 6 }}>
              <option value="false_positive">误判（FP）</option>
              <option value="false_negative">漏判（FN）</option>
              <option value="other">其他</option>
            </select>
            <select value={form.priority} onChange={(e) => setForm({ ...form, priority: e.target.value })} style={{ flex: 1, padding: 6, background: '#11151f', color: '#e6e9f0', border: '1px solid #2a3142', borderRadius: 6 }}>
              <option value="high">高优先级</option>
              <option value="medium">中优先级</option>
              <option value="low">低优先级</option>
            </select>
            <select value={form.expected_verdict} onChange={(e) => setForm({ ...form, expected_verdict: e.target.value })} style={{ flex: 1, padding: 6, background: '#11151f', color: '#e6e9f0', border: '1px solid #2a3142', borderRadius: 6 }}>
              <option value="OK">期望 OK</option>
              <option value="NG">期望 NG</option>
            </select>
          </div>
          <label className="muted">样本（工作区文件）</label>
          <select
            value={form.sample}
            onChange={(e) => setForm({ ...form, sample: e.target.value })}
            style={{ padding: 6, background: '#11151f', color: '#e6e9f0', border: '1px solid #2a3142', borderRadius: 6 }}
          >
            <option value="">选择样本…</option>
            {files.filter((f) => /\.(png|jpg|jpeg|bmp|webp)$/i.test(f.path)).map((f) => (
              <option key={f.path} value={f.path}>{f.path}</option>
            ))}
          </select>
          <label className="muted">期望结果 / 问题描述</label>
          <Input value={form.expected} onChange={(e) => setForm({ ...form, expected: e.target.value })} placeholder="期望是 …；与正常版本相比变了 …" />
          <Input.TextArea rows={3} value={form.note} onChange={(e) => setForm({ ...form, note: e.target.value })} placeholder="备注（可选）" />
        </div>
      </Modal>

      <Modal open={!!compareResult} title="版本对比" footer={null} onCancel={() => setCompareResult(null)} width={620}>
        {compareResult && (
          <div>
            <div className="stat-row">
              <div className="stat"><b>{String(compareResult.changed ?? '—')}</b>发生变化</div>
              <div className="stat"><b>{String(compareResult.verdict_fixed ?? '—')}</b>已符合期望</div>
              <div className="stat"><b>{String(compareResult.sample ?? '—')}</b>样本</div>
            </div>
            <pre className="code" style={{ maxHeight: 320 }}>{JSON.stringify(compareResult, null, 2)}</pre>
          </div>
        )}
      </Modal>
    </div>
  )
}

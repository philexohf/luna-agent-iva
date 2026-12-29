import { useCallback, useEffect, useState } from 'react'
import { Button, Input, Modal, Tag, message } from 'antd'
import { endpoints } from '../api/endpoints'
import type { QualityGate, Solution } from '../api/types'

function VersionComparison({ gate }: { gate: QualityGate }) {
  if (!gate.candidate) return null
  const percent = (value: number | null) => value === null ? '—' : (value * 100).toFixed(1) + '%'
  return (
    <section style={{ marginBlock: 12, overflowWrap: 'anywhere' }}>
      <strong>回归集 · {gate.size} 张</strong>
      {gate.limits && <span className="muted">　误检上限 {gate.limits.max_fp} · 漏检上限 {gate.limits.max_fn}</span>}
      <table style={{ width: '100%', textAlign: 'left', marginBlock: 6 }}>
        <thead><tr><th>版本</th><th>准确率</th><th>召回率</th><th>误检</th><th>漏检</th></tr></thead>
        <tbody>
          {[gate.baseline, gate.candidate].map((row, i) => row && (
            <tr key={row.run_id} title={row.run_id}>
              <td>{i ? '当前' : '基线'} v{row.version}</td>
              <td>{percent(row.accuracy)}</td><td>{percent(row.recall)}</td>
              <td>{row.fp}</td><td>{row.fn}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {gate.introduced && gate.fixed && (
        <details>
          <summary style={{ cursor: 'pointer' }}>新增误判 {gate.introduced.length} · 修复误判 {gate.fixed.length}</summary>
          <div>新增：{gate.introduced.join('、') || '无'}</div>
          <div>修复：{gate.fixed.join('、') || '无'}</div>
        </details>
      )}
    </section>
  )
}

interface Props {
  projectId: string | null
  refreshTick: number
  onRefresh: () => void
  onUnauthorized: () => void
}

export function DeploymentTab({ projectId, refreshTick, onRefresh, onUnauthorized }: Props) {
  const [solutions, setSolutions] = useState<Solution[]>([])
  const [deployments, setDeployments] = useState<Array<Record<string, unknown>>>([])
  const [solutionId, setSolutionId] = useState('')
  const [targetEnvText, setTargetEnvText] = useState('{"cuda": false, "python": "3.12"}')
  const [checkResult, setCheckResult] = useState<Awaited<ReturnType<typeof endpoints.deploymentCheck>> | null>(null)
  const [busy, setBusy] = useState(false)
  const [detail, setDetail] = useState<Record<string, unknown> | null>(null)
  const [acceptTarget, setAcceptTarget] = useState<Record<string, unknown> | null>(null)
  const [expectedDisplay, setExpectedDisplay] = useState('')
  const [verifier, setVerifier] = useState('')

  const handleErr = useCallback((e: unknown) => {
    const err = e as Error & { status?: number }
    if (err.status === 401) onUnauthorized()
    else message.error(err.message || '操作失败')
  }, [onUnauthorized])

  const load = useCallback(async () => {
    if (!projectId) {
      setSolutions([])
      setDeployments([])
      return
    }
    try {
      const [sol, dep] = await Promise.all([endpoints.solutions(projectId), endpoints.deployments(projectId)])
      setSolutions(sol.solutions)
      setDeployments(dep.deployments)
      setSolutionId(prev => sol.solutions.some(s => s.id === prev) ? prev : sol.solutions[0]?.id || '')
    } catch (e) {
      handleErr(e)
    }
  }, [projectId, handleErr])

  useEffect(() => {
    void load()
  }, [load, refreshTick])

  useEffect(() => {
    setCheckResult(null)
  }, [projectId, solutionId, targetEnvText, refreshTick])

  const parseTarget = (): Record<string, unknown> => {
    try {
      const data = JSON.parse(targetEnvText || '{}')
      return data && typeof data === 'object' ? data : {}
    } catch {
      message.error('target_env 不是合法 JSON')
      throw new Error('invalid target_env')
    }
  }

  const doCheck = async () => {
    if (!projectId) return
    try {
      const target = parseTarget()
      setBusy(true)
      const data = await endpoints.deploymentCheck(projectId, { solution_id: solutionId || undefined, target_env: target })
      setCheckResult(data)
    } catch (e) {
      if ((e as Error).message !== 'invalid target_env') handleErr(e)
    } finally {
      setBusy(false)
    }
  }

  const doPackage = async () => {
    if (!projectId) return
    let target: Record<string, unknown>
    try {
      target = parseTarget()
    } catch {
      return
    }
    const confirmed = await new Promise<boolean>((resolve) => {
      Modal.confirm({
        title: '生成部署包',
        content: '将生成部署包（模型 / 配置 / 自检脚本）并写入项目，确认继续？',
        okText: '生成',
        cancelText: '取消',
        onOk: () => resolve(true),
        onCancel: () => resolve(false),
      })
    })
    if (!confirmed) return
    setBusy(true)
    try {
      const data = await endpoints.packageDeployment(projectId, {
        solution_id: solutionId || undefined,
        target_env: target,
        include_weights: true,
      })
      message.success(`部署包已生成：${String(data.deployment_id || '')}`)
      await load()
      onRefresh()
    } catch (e) {
      if ((e as Error).message !== 'invalid target_env') handleErr(e)
    } finally {
      setBusy(false)
    }
  }

  const doVerify = async (id: string) => {
    try {
      setBusy(true)
      const data = await endpoints.verifyDeployment(id)
      const dep = data.deployment
      message[dep.verification && (dep.verification as { ok?: boolean }).ok ? 'success' : 'error'](
        `验证完成：${(dep.verification as { ok?: boolean })?.ok ? '通过' : '失败'}`,
      )
      await load()
    } catch (e) {
      handleErr(e)
    } finally {
      setBusy(false)
    }
  }

  const openAccept = (dep: Record<string, unknown>) => {
    setAcceptTarget(dep)
    setExpectedDisplay(typeof dep.expected_display === 'string' ? dep.expected_display : '')
    setVerifier('')
  }

  const doAccept = async () => {
    if (!acceptTarget) return
    if (!expectedDisplay.trim()) return message.warning('请填写安装后预期显示/行为')
    try {
      setBusy(true)
      const data = await endpoints.acceptDeployment(String(acceptTarget.deployment_id), {
        expected_display: expectedDisplay.trim(),
        verifier: verifier.trim(),
        auto_verify: true,
      })
      const acc = data.deployment.acceptance as { status?: string } | null
      message[acc?.status === 'passed' ? 'success' : 'error'](`验收${acc?.status === 'passed' ? '通过' : '未通过'}`)
      setAcceptTarget(null)
      await load()
    } catch (e) {
      handleErr(e)
    } finally {
      setBusy(false)
    }
  }

  return (
    <div>
      <div className="panel-head">
        <h2 style={{ margin: 0 }}>部署与验收</h2>
      </div>

      <div style={{ display: 'flex', flexDirection: 'column', gap: 6, marginBottom: 8 }}>
        <label className="muted">交付方案</label>
        <select
          disabled={busy}
          value={solutionId}
          onChange={(e) => setSolutionId(e.target.value)}
          style={{ padding: 6, background: '#11151f', color: '#e6e9f0', border: '1px solid #2a3142', borderRadius: 6 }}
        >
          <option value="">（无 / 最新方案）</option>
          {solutions.map((s) => (
            <option key={s.id} value={s.id}>{s.name} v{s.version} [{s.status}]</option>
          ))}
        </select>
        <label className="muted">目标环境 JSON</label>
        <Input.TextArea disabled={busy} rows={2} value={targetEnvText} onChange={(e) => setTargetEnvText(e.target.value)} />
        <div style={{ display: 'flex', gap: 6 }}>
          <Button size="small" loading={busy} onClick={() => void doCheck()}>环境与质量检查</Button>
          <Button size="small" type="primary" loading={busy} onClick={() => void doPackage()}>生成部署包</Button>
        </div>
      </div>

      {checkResult && (
        <div className="card" style={{ marginBottom: 8 }}>
          <div>
            <Tag color={checkResult.ok ? (checkResult.quality_gate?.status === 'warn' ? 'orange' : 'green') : 'red'}>{checkResult.ok ? (checkResult.quality_gate?.status === 'warn' ? '质量未评估' : '检查通过') : '存在阻断项'}</Tag>
            <span className="muted">当前环境：{String(checkResult.environment?.platform || '')} · Python {String(checkResult.environment?.python || '')} · CUDA {String(checkResult.environment?.cuda || '')}</span>
          </div>
          {checkResult.quality_gate && <VersionComparison gate={checkResult.quality_gate} />}
          {checkResult.checks.map((c) => (
            <div key={c.name} style={{ fontSize: 12, marginTop: 3 }}>
              <Tag color={c.status === 'pass' ? 'green' : c.status === 'warn' ? 'orange' : 'red'}>{c.status}</Tag>
              <span className="mono">{c.name}</span> <span className="muted">{c.detail}</span>
            </div>
          ))}
        </div>
      )}

      <h3>部署包（{deployments.length}）</h3>
      <div className="sol-list">
        {deployments.length === 0 && <div className="muted">暂无部署包</div>}
        {deployments.map((d) => {
          const id = String(d.deployment_id || '')
          const ver = d.verification as { ok?: boolean } | null
          const acc = d.status === 'accepted' || d.status === 'acceptance_failed'
            ? d.acceptance as { status?: string } | null : null
          return (
            <div key={id} className="sol-item" style={{ cursor: 'default', alignItems: 'flex-start' }}>
              <div style={{ flex: 1, minWidth: 0 }}>
                <div>
                  <span className="mono" style={{ fontSize: 11 }}>{id}</span>{' '}
                  <Tag color={d.status === 'accepted' ? 'green' : d.status === 'packaged' ? 'blue' : 'orange'}>{String(d.status || '')}</Tag>
                  {acc?.status && <Tag color={acc.status === 'passed' ? 'green' : 'red'}>验收 {acc.status}</Tag>}
                  {d.status === 'verified' && <Tag>待验收</Tag>}
                </div>
                <div className="muted" style={{ fontSize: 11 }}>
                  方案 {String(d.solution_name || '')} v{String(d.solution_version || '')} · 自检 {ver ? (ver.ok ? '通过' : '失败') : '未执行'}
                </div>
              </div>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
                <Button size="small" loading={busy} onClick={() => void doVerify(id)}>验证</Button>
                <Button size="small" type="primary" onClick={() => openAccept(d)}>验收</Button>
                <Button size="small" onClick={() => setDetail(d)}>详情</Button>
              </div>
            </div>
          )
        })}
      </div>

      <Modal open={!!detail} title={`部署包 ${String(detail?.deployment_id || '')}`} footer={null} onCancel={() => setDetail(null)} width={680}>
        <pre className="code" style={{ maxHeight: 380 }}>{JSON.stringify(detail, null, 2)}</pre>
      </Modal>

      <Modal open={!!acceptTarget} title="交付验收" okText="确认验收" confirmLoading={busy} onOk={() => void doAccept()} onCancel={() => setAcceptTarget(null)}>
        <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
          <label className="muted">安装后预期显示 / 行为</label>
          <Input value={expectedDisplay} onChange={(e) => setExpectedDisplay(e.target.value)} placeholder="例如：右侧显示 3 帧检测结果且 NG 样本标红" />
          <label className="muted">验收人（可选）</label>
          <Input value={verifier} onChange={(e) => setVerifier(e.target.value)} />
          <div className="muted">确认时会自动执行目标机自检脚本并校验包完整性、模型权重与预期显示。</div>
        </div>
      </Modal>
    </div>
  )
}

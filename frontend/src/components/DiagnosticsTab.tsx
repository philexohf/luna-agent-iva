import { useCallback, useEffect, useState } from 'react'
import { Button, Input, Modal, message } from 'antd'
import { endpoints } from '../api/endpoints'

interface Props {
  projectId: string | null
  refreshTick: number
  onRefresh: () => void
  onUnauthorized: () => void
}

export function DiagnosticsTab({ projectId, refreshTick, onRefresh, onUnauthorized }: Props) {
  const [items, setItems] = useState<Array<Record<string, unknown>>>([])
  const [note, setNote] = useState('')
  const [busy, setBusy] = useState(false)
  const [bundle, setBundle] = useState<Record<string, unknown> | null>(null)

  const handleErr = useCallback((e: unknown) => {
    const err = e as Error & { status?: number }
    if (err.status === 401) onUnauthorized()
    else message.error(err.message || '操作失败')
  }, [onUnauthorized])

  const load = useCallback(async () => {
    if (!projectId) {
      setItems([])
      return
    }
    try {
      const data = await endpoints.diagnostics(projectId)
      setItems(data.diagnostics)
    } catch (e) {
      handleErr(e)
    }
  }, [projectId, handleErr])

  useEffect(() => {
    void load()
  }, [load, refreshTick])

  const collect = async () => {
    if (!projectId) return message.warning('请先打开项目')
    setBusy(true)
    try {
      const data = await endpoints.collectDiagnostics(projectId, note.trim())
      message.success(`诊断包已生成：${data.diagnostics_id}`)
      setNote('')
      await load()
      onRefresh()
    } catch (e) {
      handleErr(e)
    } finally {
      setBusy(false)
    }
  }

  const view = async (diagId: string) => {
    try {
      const data = await endpoints.getDiagnostics(diagId)
      setBundle(data.bundle)
    } catch (e) {
      handleErr(e)
    }
  }

  return (
    <div>
      <div className="panel-head">
        <h2 style={{ margin: 0 }}>诊断证据包</h2>
        <Button size="small" onClick={() => void load()}>刷新</Button>
      </div>
      <div className="muted" style={{ marginBottom: 6 }}>只读采集证据并打包 zip</div>
      <div style={{ display: 'flex', gap: 6, marginBottom: 10 }}>
        <Input value={note} onChange={(e) => setNote(e.target.value)} placeholder="客户反馈现象/备注（可选）" />
        <Button type="primary" loading={busy} onClick={() => void collect()} disabled={!projectId}>采集证据包</Button>
      </div>
      <div className="sol-list">
        {items.length === 0 && <div className="muted">暂无诊断包</div>}
        {items.map((d) => {
          const id = String(d.diagnostics_id || '')
          return (
            <div key={id} className="sol-item" style={{ cursor: 'default' }}>
              <span style={{ overflow: 'hidden', textOverflow: 'ellipsis' }}>
                <span className="mono" style={{ fontSize: 11 }}>{id}</span>
                <span className="muted" style={{ marginLeft: 6 }}>{String(d.created_at || '')}</span>
                {d.note ? <span className="muted" style={{ marginLeft: 6 }}>{String(d.note)}</span> : null}
              </span>
              <Button size="small" onClick={() => void view(id)}>查看</Button>
            </div>
          )
        })}
      </div>

      <Modal open={!!bundle} title={`诊断 ${String(bundle?.diagnostics_id || '')}`} footer={null} onCancel={() => setBundle(null)} width={720}>
        {bundle && (
          <div>
            <div className="stat-row">
              <div className="stat"><b>{Array.isArray(bundle.runs) ? (bundle.runs as unknown[]).length : 0}</b>runs</div>
              <div className="stat"><b>{Array.isArray(bundle.traces) ? (bundle.traces as unknown[]).length : 0}</b>traces</div>
              <div className="stat"><b>{Array.isArray(bundle.feedback) ? (bundle.feedback as unknown[]).length : 0}</b>反馈</div>
              <div className="stat"><b>{Array.isArray(bundle.cameras) ? (bundle.cameras as unknown[]).length : 0}</b>相机</div>
              <div className="stat"><b>{Array.isArray(bundle.plcs) ? (bundle.plcs as unknown[]).length : 0}</b>PLC</div>
            </div>
            <pre className="code" style={{ maxHeight: 380 }}>{JSON.stringify(bundle, null, 2)}</pre>
          </div>
        )}
      </Modal>
    </div>
  )
}

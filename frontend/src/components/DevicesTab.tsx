import { useCallback, useEffect, useState } from 'react'
import { Button, Input, Modal, Table, Tag, message } from 'antd'
import { endpoints } from '../api/endpoints'
import type { CameraInfo, CycleRecord, PLCInfo, Solution } from '../api/types'

interface Props {
  projectId: string | null
  models: Array<{ id: string; name: string; available: boolean }>
  solutions: Solution[]
  refreshTick: number
  onRefresh: () => void
  onUnauthorized: () => void
}

export function DevicesTab({ projectId, models, solutions, refreshTick, onRefresh, onUnauthorized }: Props) {
  const [cameras, setCameras] = useState<CameraInfo[]>([])
  const [plcs, setPlcs] = useState<PLCInfo[]>([])
  const [cycles, setCycles] = useState<CycleRecord[]>([])
  const [snapshots, setSnapshots] = useState<Array<{ snapshot_id: string; captured_at: string; providers: string[] }>>([])
  const [statusView, setStatusView] = useState<{ title: string; data: unknown } | null>(null)
  const [captureCam, setCaptureCam] = useState<CameraInfo | null>(null)
  const [capCount, setCapCount] = useState(3)
  const [capModel, setCapModel] = useState('builtin-anomaly-v1')
  const [capParams, setCapParams] = useState('{}')
  const [cyclePlc, setCyclePlc] = useState<PLCInfo | null>(null)
  const [cycCamera, setCycCamera] = useState('sim-camera-01')
  const [cycModel, setCycModel] = useState('builtin-anomaly-v1')
  const [cycCycles, setCycCycles] = useState(1)
  const [cycFrames, setCycFrames] = useState(1)
  const [cycAutoReject, setCycAutoReject] = useState(true)
  const [cycSolution, setCycSolution] = useState('')
  const [busy, setBusy] = useState(false)
  const [lastCapture, setLastCapture] = useState<{ acquisitionId: string; files: string[]; runId: string | null } | null>(null)
  const [previewFile, setPreviewFile] = useState<string | null>(null)

  const handleErr = useCallback((e: unknown) => {
    const err = e as Error & { status?: number }
    if (err.status === 401) onUnauthorized()
    else message.error(err.message || '操作失败')
  }, [onUnauthorized])

  const loadDevices = useCallback(async () => {
    try {
      const [cams, plcData, snaps] = await Promise.all([endpoints.cameras(), endpoints.plcs(), endpoints.deviceSnapshots()])
      setCameras(cams.cameras)
      setPlcs(plcData.plcs)
      setSnapshots(snaps.snapshots)
      if (cams.cameras[0]) setCycCamera((prev) => (cams.cameras.some((c) => c.id === prev) ? prev : cams.cameras[0].id))
    } catch (e) {
      handleErr(e)
    }
  }, [handleErr])

  const loadCycles = useCallback(async () => {
    if (!projectId) {
      setCycles([])
      return
    }
    try {
      const data = await endpoints.cycles(projectId, 30)
      setCycles(data.cycles)
    } catch (e) {
      handleErr(e)
    }
  }, [projectId, handleErr])

  useEffect(() => {
    setLastCapture(null)
  }, [projectId])

  useEffect(() => {
    void loadDevices()
  }, [loadDevices, refreshTick])

  useEffect(() => {
    void loadCycles()
  }, [loadCycles, refreshTick])

  const showCamStatus = async (cam: CameraInfo) => {
    try {
      const data = await endpoints.cameraStatus(cam.id)
      setStatusView({ title: `相机状态：${cam.name}`, data: data.status })
    } catch (e) {
      handleErr(e)
    }
  }

  const showPlcStatus = async (plc: PLCInfo) => {
    try {
      const data = await endpoints.plcStatus(plc.id)
      setStatusView({ title: `PLC 状态：${plc.name}`, data: data.status })
    } catch (e) {
      handleErr(e)
    }
  }

  const openCapture = (cam: CameraInfo) => {
    setCaptureCam(cam)
    setCapCount(3)
    setCapModel(models[0]?.id || 'builtin-anomaly-v1')
    setCapParams('{}')
  }

  const doCapture = async () => {
    if (!captureCam || !projectId) return
    let params: Record<string, unknown> = {}
    try {
      params = JSON.parse(capParams || '{}')
    } catch {
      return message.error('params 不是合法 JSON')
    }
    setBusy(true)
    try {
      const data = await endpoints.captureCamera(captureCam.id, {
        project_id: projectId,
        count: capCount,
        model_id: capModel || undefined,
        params,
      })
      message.success(`采集完成：${data.acquisition_id}${data.run_id ? ` / run ${data.run_id}` : ''}`)
      setLastCapture({ acquisitionId: data.acquisition_id, files: data.files, runId: data.run_id })
      setCaptureCam(null)
      onRefresh()
      await loadDevices()
    } catch (e) {
      handleErr(e)
    } finally {
      setBusy(false)
    }
  }

  const openCycle = (plc: PLCInfo) => {
    setCyclePlc(plc)
    setCycCamera(cameras[0]?.id || 'sim-camera-01')
    setCycModel(models[0]?.id || 'builtin-anomaly-v1')
    setCycCycles(1)
    setCycFrames(1)
    setCycAutoReject(true)
    setCycSolution(solutions[0]?.id || '')
  }

  const doCycle = async () => {
    if (!cyclePlc || !projectId) return
    setBusy(true)
    try {
      const data = await endpoints.runPlcCycle(cyclePlc.id, {
        project_id: projectId,
        camera_id: cycCamera,
        model_id: cycModel,
        cycles: cycCycles,
        frames_per_trigger: cycFrames,
        auto_reject: cycAutoReject,
        solution_id: cycSolution || undefined,
      })
      message.success(`触发闭环完成：NG ${data.ng}/${data.total}`)
      setCyclePlc(null)
      onRefresh()
      await loadCycles()
      await loadDevices()
    } catch (e) {
      handleErr(e)
    } finally {
      setBusy(false)
    }
  }

  const createSnapshot = async () => {
    if (!projectId) return message.warning('请先打开项目')
    try {
      const data = await endpoints.createDeviceSnapshot(projectId)
      message.success(`已创建快照 ${data.snapshot_id}`)
      await loadDevices()
    } catch (e) {
      handleErr(e)
    }
  }

  const restoreSnapshot = (snapshotId: string) => {
    if (!projectId) return
    Modal.confirm({
      title: '恢复设备快照',
      content: `将恢复相机/PLC 参数与 IO 状态到快照 ${snapshotId}，确认？`,
      okText: '恢复',
      cancelText: '取消',
      onOk: async () => {
        try {
          const data = await endpoints.restoreDeviceSnapshot(snapshotId, projectId)
          message.success(`已恢复：${data.restored.join(', ')}`)
          await loadDevices()
        } catch (e) {
          handleErr(e)
        }
      },
    })
  }

  return (
    <div>
      <div className="panel-head">
        <h2 style={{ margin: 0 }}>采集与设备</h2>
      </div>

      <h3>相机</h3>
      <div className="sol-list">
        {cameras.map((cam) => (
          <div key={cam.id} className="sol-item" style={{ cursor: 'default' }}>
            <span>
              {cam.name} <span className="muted">({cam.id} · {cam.type})</span>{' '}
              <Tag color={cam.enabled ? (cam.available ? 'green' : 'red') : 'default'}>{cam.enabled ? (cam.available ? '在线' : '离线') : '停用'}</Tag>
            </span>
            <span style={{ display: 'flex', gap: 4 }}>
              <Button size="small" onClick={() => void showCamStatus(cam)}>状态</Button>
              <Button size="small" type="primary" onClick={() => openCapture(cam)} disabled={!projectId}>采集</Button>
            </span>
          </div>
        ))}
        {cameras.length === 0 && <div className="muted">暂无相机配置</div>}
      </div>

      {lastCapture && projectId && lastCapture.files.length > 0 && (
        <div className="capture-result">
          <div className="capture-result-head">
            <span>
              最近采集 <span className="mono">{lastCapture.acquisitionId}</span>
              {lastCapture.runId ? <span className="muted"> / run {lastCapture.runId}</span> : null}
            </span>
            <span className="muted">{lastCapture.files.length} 张</span>
          </div>
          <div className="capture-gallery">
            {lastCapture.files.map((file) => (
              <button
                type="button"
                key={file}
                className="capture-thumb"
                title={file}
                onClick={() => setPreviewFile(endpoints.fileUrl(projectId, file))}
              >
                <img src={endpoints.fileUrl(projectId, file)} alt={file} loading="lazy" />
                <span>{file.split('/').pop()}</span>
              </button>
            ))}
          </div>
          <div className="capture-path">保存目录：{lastCapture.files[0].split('/').slice(0, -1).join('/')}</div>
        </div>
      )}

      <h3>PLC / 触发闭环</h3>
      <div className="sol-list">
        {plcs.map((plc) => (
          <div key={plc.id} className="sol-item" style={{ cursor: 'default' }}>
            <span>
              {plc.name} <span className="muted">({plc.id} · {plc.type})</span>{' '}
              <Tag color={plc.enabled ? (plc.available ? 'green' : 'orange') : 'default'}>{plc.enabled ? (plc.available ? '在线' : '离线') : '停用'}</Tag>
            </span>
            <span style={{ display: 'flex', gap: 4 }}>
              <Button size="small" onClick={() => void showPlcStatus(plc)}>状态</Button>
              <Button size="small" type="primary" onClick={() => openCycle(plc)} disabled={!projectId || cameras.length === 0}>运行周期</Button>
            </span>
          </div>
        ))}
        {plcs.length === 0 && <div className="muted">暂无 PLC 配置</div>}
      </div>

      <h3>周期记录（{cycles.length}）</h3>
      <Table
        size="small"
        pagination={{ pageSize: 5, hideOnSinglePage: true }}
        rowKey="cycle_id"
        dataSource={cycles}
        columns={[
          { title: '周期', width: 60, render: (_: unknown, r: CycleRecord) => `#${r.cycle_index}` },
          {
            title: '判定',
            width: 80,
            render: (_: unknown, r: CycleRecord) =>
              r.verdict ? <Tag color={r.verdict === 'NG' ? 'red' : 'green'}>{r.verdict}</Tag> : <Tag>{r.status}</Tag>,
          },
          { title: 'run_id', dataIndex: 'run_id', ellipsis: true, render: (v: string) => v || '—' },
          { title: 'reject', width: 70, render: (_: unknown, r: CycleRecord) => String(r.signals_after?.reject ?? '—') },
        ]}
      />

      <h3>设备快照</h3>
      <div style={{ display: 'flex', gap: 6, marginBottom: 6 }}>
        <Button size="small" onClick={() => void createSnapshot()} disabled={!projectId}>创建快照</Button>
      </div>
      <div className="sol-list">
        {snapshots.slice(0, 8).map((s) => (
          <div key={s.snapshot_id} className="sol-item" style={{ cursor: 'default' }}>
            <span className="mono" style={{ fontSize: 11 }}>
              {s.snapshot_id} <span className="muted">({s.providers.join(', ')})</span>
            </span>
            <Button size="small" onClick={() => restoreSnapshot(s.snapshot_id)}>恢复</Button>
          </div>
        ))}
        {snapshots.length === 0 && <div className="muted">暂无快照</div>}
      </div>

      <Modal open={!!statusView} title={statusView?.title} footer={null} onCancel={() => setStatusView(null)} width={560}>
        <pre className="code" style={{ maxHeight: 360 }}>{JSON.stringify(statusView?.data, null, 2)}</pre>
      </Modal>

      <Modal open={!!previewFile} title="采集预览" footer={null} onCancel={() => setPreviewFile(null)} width={760}>
        {previewFile && <img src={previewFile} alt="采集预览" style={{ maxWidth: '100%', borderRadius: 6 }} />}
      </Modal>

      <Modal open={!!captureCam} title={`采集 ${captureCam?.name || ''}`} okText="采集" confirmLoading={busy} onOk={() => void doCapture()} onCancel={() => setCaptureCam(null)}>
        <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
          <label className="muted">采集帧数</label>
          <Input type="number" min={1} max={50} value={capCount} onChange={(e) => setCapCount(parseInt(e.target.value || '1', 10))} />
          <label className="muted">采集后推理模型</label>
          <select value={capModel} onChange={(e) => setCapModel(e.target.value)} style={{ padding: 6, background: '#11151f', color: '#e6e9f0', border: '1px solid #2a3142', borderRadius: 6 }}>
            <option value="">不推理</option>
            {models.map((m) => (
              <option key={m.id} value={m.id}>{m.name}（{m.id}）{m.available ? '' : ' [不可用]'}</option>
            ))}
          </select>
          <label className="muted">相机参数 JSON（可选，如 exposure_us）</label>
          <Input.TextArea rows={3} value={capParams} onChange={(e) => setCapParams(e.target.value)} />
        </div>
      </Modal>

      <Modal open={!!cyclePlc} title={`触发周期 ${cyclePlc?.name || ''}`} okText="运行" confirmLoading={busy} onOk={() => void doCycle()} onCancel={() => setCyclePlc(null)} width={560}>
        <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
          <label className="muted">相机</label>
          <select value={cycCamera} onChange={(e) => setCycCamera(e.target.value)} style={{ padding: 6, background: '#11151f', color: '#e6e9f0', border: '1px solid #2a3142', borderRadius: 6 }}>
            {cameras.map((c) => (
              <option key={c.id} value={c.id}>{c.name}（{c.id}）</option>
            ))}
          </select>
          <label className="muted">视觉模型</label>
          <select value={cycModel} onChange={(e) => setCycModel(e.target.value)} style={{ padding: 6, background: '#11151f', color: '#e6e9f0', border: '1px solid #2a3142', borderRadius: 6 }}>
            {models.map((m) => (
              <option key={m.id} value={m.id}>{m.id}</option>
            ))}
          </select>
          <label className="muted">绑定方案（可选）</label>
          <select value={cycSolution} onChange={(e) => setCycSolution(e.target.value)} style={{ padding: 6, background: '#11151f', color: '#e6e9f0', border: '1px solid #2a3142', borderRadius: 6 }}>
            <option value="">不绑定</option>
            {solutions.map((s) => (
              <option key={s.id} value={s.id}>{s.name} v{s.version}</option>
            ))}
          </select>
          <div style={{ display: 'flex', gap: 8 }}>
            <div style={{ flex: 1 }}>
              <label className="muted">周期数</label>
              <Input type="number" min={1} max={20} value={cycCycles} onChange={(e) => setCycCycles(parseInt(e.target.value || '1', 10))} />
            </div>
            <div style={{ flex: 1 }}>
              <label className="muted">每周期帧数</label>
              <Input type="number" min={1} max={20} value={cycFrames} onChange={(e) => setCycFrames(parseInt(e.target.value || '1', 10))} />
            </div>
          </div>
          <label style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            <input type="checkbox" checked={cycAutoReject} onChange={(e) => setCycAutoReject(e.target.checked)} />
            <span className="muted">NG 时置位 reject 信号</span>
          </label>
        </div>
      </Modal>
    </div>
  )
}

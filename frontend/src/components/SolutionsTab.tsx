import { useCallback, useEffect, useState } from 'react'
import { Button, Image, Input, Modal, Table, Tag, message } from 'antd'
import { endpoints, type PreviewResponse, type SolutionDetail } from '../api/endpoints'
import { TrainingPanel } from './TrainingPanel'
import { ExperimentPanel } from './ExperimentPanel'
import type { Solution } from '../api/types'

interface Props {
  projectId: string | null
  models: Array<{ id: string; name: string; available: boolean; framework?: string; labels?: string[] }>
  refreshTick: number
  onRefresh: () => void
  onUnauthorized: () => void
}

const statusColor: Record<string, string> = { draft: 'default', previewing: 'blue', exported: 'green', archived: 'orange' }

export function SolutionsTab({ projectId, models: shared, refreshTick, onRefresh, onUnauthorized }: Props) {
  const [scoped, setScoped] = useState<{ pid: string; items: Props['models'] }>()
  const models = scoped?.pid === projectId ? [...shared, ...scoped.items] : shared
  const [solutions, setSolutions] = useState<Solution[]>([])
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [detail, setDetail] = useState<SolutionDetail | null>(null)
  const [preview, setPreview] = useState<PreviewResponse | null>(null)
  const [createOpen, setCreateOpen] = useState(false)
  const [name, setName] = useState('端子缺陷检测')
  const [specText, setSpecText] = useState(JSON.stringify({
    model: { id: 'builtin-anomaly-v1' },
    params: { score_threshold: 0.5 },
    truth_path: 'truth.json',
  }, null, 2))
  const [edit, setEdit] = useState<{ id: string; version: number; action: 'patch' | 'rollback' } | null>(null)
  const [patchText, setPatchText] = useState('{"params":{"score_threshold":0.55}}')
  const [patchReason, setPatchReason] = useState('参数调整')
  const [rollbackVersion, setRollbackVersion] = useState(1)
  const [diffOpen, setDiffOpen] = useState(false)
  const [diffV1, setDiffV1] = useState(1)
  const [diffV2, setDiffV2] = useState(2)
  const [diffChanges, setDiffChanges] = useState<Array<{ path: string; old: unknown; new: unknown; kind: string }>>([])
  const [compareOpen, setCompareOpen] = useState(false)
  const [compareRows, setCompareRows] = useState<Array<{ solution_id: string; name: string; version: number; status: string; title: string; cost: string; risk: string; validation: string; recommended: boolean }>>([])
  const [inferOpen, setInferOpen] = useState(false)
  const [inferModel, setInferModel] = useState('')
  const [inferFiles, setInferFiles] = useState<Array<{ path: string; size: number }>>([])
  const [inferImages, setInferImages] = useState<string[]>([])
  const [inferParams, setInferParams] = useState('{}')
  const [inferSolution, setInferSolution] = useState('')
  const [inferDevice, setInferDevice] = useState('auto')
  const [inferRunning, setInferRunning] = useState(false)
  const [inferResult, setInferResult] = useState<Record<string, unknown> | null>(null)

  const handleErr = useCallback((e: unknown) => {
    const err = e as Error & { status?: number }
    if (err.status === 401) onUnauthorized()
    else message.error(err.message || '操作失败')
  }, [onUnauthorized])

  const loadSolutions = useCallback(async () => {
    if (!projectId) {
      setSolutions([])
      setSelectedId(null)
      setDetail(null)
      setPreview(null)
      return
    }
    try {
      const data = await endpoints.solutions(projectId)
      setSolutions(data.solutions)
      if (selectedId && !data.solutions.some((s) => s.id === selectedId)) {
        setSelectedId(null)
        setDetail(null)
        setPreview(null)
      }
    } catch (e) {
      handleErr(e)
    }
  }, [projectId, selectedId, handleErr])

  const loadDetail = useCallback(async (sid: string) => {
    try {
      setDetail(await endpoints.solution(sid))
      setPreview(null)
    } catch (e) {
      handleErr(e)
    }
  }, [handleErr])

  useEffect(() => {
    void loadSolutions()
  }, [loadSolutions, refreshTick])

  useEffect(() => {
    if (selectedId) void loadDetail(selectedId)
    else {
      setDetail(null)
      setPreview(null)
    }
  }, [selectedId, loadDetail])

  const createSolution = async () => {
    if (!projectId) return message.warning('请先打开项目')
    if (!name.trim()) return message.warning('请输入方案名称')
    let spec: Record<string, unknown>
    try {
      spec = JSON.parse(specText || '{}')
    } catch {
      return message.error('spec 不是合法 JSON')
    }
    try {
      const data = await endpoints.createSolution(projectId, name.trim(), spec)
      message.success(`已创建方案 ${data.solution.name}`)
      setCreateOpen(false)
      setSelectedId(data.solution.id)
      onRefresh()
      await loadSolutions()
    } catch (e) {
      handleErr(e)
    }
  }

  const doCompare = async () => {
    if (!projectId) return
    try {
      const data = await endpoints.solutionCompare(projectId)
      setCompareRows(data.proposals)
      setCompareOpen(true)
    } catch (e) {
      handleErr(e)
    }
  }

  const openInfer = async () => {
    if (!projectId) return message.warning('请先打开项目')
    try {
      const data = await endpoints.files(projectId)
      const imgs = data.files.filter((f) => f.readable && /\.(png|jpg|jpeg|bmp|webp)$/i.test(f.path))
      setInferFiles(imgs)
      const available = models.filter((m) => m.available)
      const configured = detail?.solution.id === selectedId ? detail?.spec?.model : undefined
      const configuredId = configured && typeof configured === 'object' && 'id' in configured ? configured.id : undefined
      const chosen = available.find(m => m.id === configuredId) || available.find(m => m.id === inferModel) || available[0]
      const modelId = chosen?.id || ''
      setInferModel(modelId)
      setInferParams(inferParamsFor(chosen?.framework))
      setInferImages(imgs[0] ? [imgs[0].path] : [])
      setInferSolution(selectedId || '')
      setInferDevice('auto')
      setInferResult(null)
      setInferOpen(true)
    } catch (e) {
      handleErr(e)
    }
  }

  const inferParamsFor = (framework?: string) => {
    const fw = String(framework || models.find((m) => m.id === inferModel)?.framework || '').toLowerCase()
    if (fw === 'mobile_binary' || fw === 'local_yolo') return '{}'
    if (['ultralytics', 'yolo', 'yolov8', 'yolov11', 'yolov12'].includes(fw)) {
      return JSON.stringify({ conf: 0.25, iou: 0.45, imgsz: 640, max_det: 300 }, null, 2)
    }
    return JSON.stringify({ score_threshold: 0.5, min_area: 16 }, null, 2)
  }

  const changeInferModel = (modelId: string) => {
    setInferModel(modelId)
    const m = models.find((x) => x.id === modelId)
    setInferParams(inferParamsFor(m?.framework))
  }

  const toggleInferImage = (path: string) => {
    setInferImages((prev) => (prev.includes(path) ? prev.filter((x) => x !== path) : [...prev, path]))
  }

  const doInfer = async () => {
    if (!projectId) return
    if (!inferModel) return message.warning('请选择模型')
    if (inferImages.length === 0) return message.warning('请至少选择一张工作区图片')
    let params: Record<string, unknown> | undefined
    try {
      const parsed = JSON.parse(inferParams || '{}')
      params = parsed && typeof parsed === 'object' ? parsed : undefined
    } catch {
      return message.error('params 不是合法 JSON')
    }
    setInferRunning(true)
    try {
      const data = await endpoints.visionRun(projectId, {
        model_id: inferModel,
        images: inferImages,
        params,
        solution_id: inferSolution || undefined,
        device: inferDevice,
      })
      setInferResult({ run_id: data.run_id, metrics: data.run.results?.length, results: data.run.results })
      message.success(`推理完成：${data.run_id}（${data.run.results?.length || 0} 帧）`)
      onRefresh()
      await loadSolutions()
      if (inferSolution) {
        setSelectedId(inferSolution)
        await loadDetail(inferSolution)
        try {
          setPreview(await endpoints.previewSolution(inferSolution))
        } catch {
          /* ignore */
        }
      }
    } catch (e) {
      handleErr(e)
    } finally {
      setInferRunning(false)
    }
  }

  const doPreview = async () => {
    if (!selectedId) return
    try {
      setPreview(await endpoints.previewSolution(selectedId))
    } catch (e) {
      handleErr(e)
    }
  }

  const doPatch = async () => {
    if (!edit || edit.id !== selectedId) return
    let patch: Record<string, unknown>
    try {
      patch = JSON.parse(patchText || '{}')
    } catch {
      return message.error('patch 不是合法 JSON')
    }
    try {
      const data = await endpoints.applySolution(selectedId, patch, patchReason, edit.version)
      message.success(`已生成 v${data.version.version}`)
      setEdit(null)
      await loadDetail(selectedId)
      await loadSolutions()
      onRefresh()
    } catch (e) {
      handleErr(e)
      if ((e as { status?: number }).status === 409) {
        setEdit(null)
        await loadDetail(selectedId)
        await loadSolutions()
      }
    }
  }

  const doRollback = async () => {
    if (!edit || edit.id !== selectedId) return
    try {
      const data = await endpoints.rollbackSolution(selectedId, rollbackVersion, edit.version)
      message.success(`已回滚并生成 v${data.version.version}`)
      setEdit(null)
      await loadDetail(selectedId)
      await loadSolutions()
      onRefresh()
    } catch (e) {
      handleErr(e)
      if ((e as { status?: number }).status === 409) {
        setEdit(null)
        await loadDetail(selectedId)
        await loadSolutions()
      }
    }
  }

  const doDiff = async () => {
    if (!selectedId) return
    try {
      const data = await endpoints.solutionDiff(selectedId, diffV1, diffV2)
      setDiffChanges(data.changes)
    } catch (e) {
      handleErr(e)
    }
  }

  const doExport = async () => {
    if (!selectedId) return
    try {
      const data = await endpoints.exportSolution(selectedId)
      message.success(`已导出：${data.package_dir}`)
      await loadDetail(selectedId)
      await loadSolutions()
      onRefresh()
    } catch (e) {
      handleErr(e)
    }
  }

  return (
    <div>
      <div className="panel-head">
        <div style={{ display: 'flex', gap: 6, alignItems: 'center', flexWrap: 'wrap' }}>
          {projectId && <TrainingPanel key={projectId} pid={projectId} onError={handleErr}
            onModels={items => setScoped({ pid: projectId, items })} />}
          <Button type="primary" size="small" onClick={() => setCreateOpen(true)} disabled={!projectId}>
            新建方案
          </Button>
          <Button size="small" onClick={() => void doCompare()} disabled={!projectId || solutions.length === 0}>
            候选对比
          </Button>
          <Button size="small" type="primary" onClick={() => void openInfer()} disabled={!projectId}>
            模型推理
          </Button>
        </div>
        <span className="muted">{models.length} 模型</span>
      </div>

      <div className="sol-list">
        {solutions.length === 0 && <div className="muted">暂无方案</div>}
        {solutions.map((s) => (
          <div key={s.id} className={`sol-item ${s.id === selectedId ? 'active' : ''}`} onClick={() => setSelectedId(s.id)}>
            <span>{s.name}</span>
            <span>
              <Tag color={statusColor[s.status] || 'default'}>v{s.version} {s.status}</Tag>
            </span>
          </div>
        ))}
      </div>

      {detail && detail.solution.id === selectedId && (
        <div>
          <div className="stat-row">
            <div className="stat"><b>v{detail.solution.version}</b>当前版本</div>
            <div className="stat"><b>{detail.solution.status}</b>状态</div>
            <div className="stat"><b>{detail.versions.length}</b>历史版本</div>
            <div className="stat"><b>{detail.artifacts.length}</b>制品</div>
          </div>
          <div className="row" style={{ display: 'flex', gap: 6, flexWrap: 'wrap', marginBottom: 8 }}>
            <Button size="small" onClick={() => void doPreview()}>预览</Button>
            <Button size="small" onClick={() => setEdit({ id: detail.solution.id, version: detail.solution.version, action: 'patch' })}>改参数</Button>
            <ExperimentPanel key={detail.solution.id} sid={detail.solution.id} version={detail.solution.version}
              onError={handleErr} onApplied={() => { void loadDetail(detail.solution.id); onRefresh() }} />
            <Button size="small" onClick={() => setEdit({ id: detail.solution.id, version: detail.solution.version, action: 'rollback' })}>回滚</Button>
            <Button size="small" onClick={() => setDiffOpen(true)}>版本差异</Button>
            <Button size="small" type="primary" onClick={() => void doExport()}>导出脚本包</Button>
          </div>
          <pre className="code" style={{ maxHeight: 160 }}>{JSON.stringify(detail.spec, null, 2)}</pre>
          <div className="muted mono" style={{ marginTop: 4 }}>spec_hash: {detail.spec_hash}</div>
          {detail.artifacts.length > 0 && (
            <div style={{ marginTop: 8 }}>
              <h3>制品</h3>
              {detail.artifacts.map((a) => (
                <div key={a.id} className="muted mono" style={{ fontSize: 11, marginBottom: 2 }}>
                  {a.kind} v{a.version} · {a.sha256.slice(0, 16)}… · {a.path}
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {preview && (
        <div style={{ marginTop: 12 }}>
          <h3>预览 {preview.verified ? <Tag color="green">已验证</Tag> : <Tag color="orange">未验证</Tag>}</h3>
          {preview.latest_run ? (
            <>
              <div className="stat-row">
                <div className="stat"><b>{preview.latest_run.metrics?.ng as number ?? '?'}/{preview.latest_run.metrics?.total as number ?? '?'}</b>NG / 总数</div>
                <div className="stat"><b>{preview.latest_run.id}</b>run_id</div>
                <div className="stat"><b>v{preview.version}</b>方案版本</div>
              </div>
              {preview.overlay_urls.length > 0 && (
                <div className="thumb-grid">
                  <Image.PreviewGroup>
                    {preview.overlay_urls.map((url, i) => (
                      <div key={url} className="thumb-card">
                        <Image src={url} height={110} style={{ objectFit: 'cover' }} />
                        <div className="cap">{(preview.latest_run?.results?.[i]?.file || `overlay ${i}`)}</div>
                      </div>
                    ))}
                  </Image.PreviewGroup>
                </div>
              )}
              <Table
                size="small"
                pagination={false}
                rowKey="file"
                dataSource={preview.latest_run.results}
                columns={[
                  { title: '文件', dataIndex: 'file', ellipsis: true },
                  {
                    title: '判定',
                    dataIndex: 'verdict',
                    width: 70,
                    render: (v: string) => <Tag color={v === 'NG' ? 'red' : 'green'}>{v}</Tag>,
                  },
                  { title: '分数', dataIndex: 'score', width: 70 },
                  { title: '缺陷数', width: 70, render: (_: unknown, r: { defects?: unknown[] }) => (r.defects || []).length },
                ]}
              />
            </>
          ) : (
            <div className="muted">暂无执行记录</div>
          )}
        </div>
      )}

      <Modal open={inferOpen} title="模型推理" footer={null} onCancel={() => setInferOpen(false)} width={760}>
        <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
          <div style={{ display: 'flex', gap: 8 }}>
            <div style={{ flex: 1 }}>
              <label className="muted">视觉模型</label>
              <select
                value={inferModel}
                onChange={(e) => changeInferModel(e.target.value)}
                style={{ width: '100%', padding: 6, background: '#11151f', color: '#e6e9f0', border: '1px solid #2a3142', borderRadius: 6 }}
              >
                {models.map((m) => (
                  <option key={m.id} value={m.id} disabled={!m.available}>
                    {m.name}（{m.id} · {m.framework || 'unknown'}）{m.available ? '' : ' [不可用]'}
                  </option>
                ))}
              </select>
            </div>
            <div style={{ width: 120 }}>
              <label className="muted">设备</label>
              <select value={inferDevice} onChange={(e) => setInferDevice(e.target.value)} style={{ width: '100%', padding: 6, background: '#11151f', color: '#e6e9f0', border: '1px solid #2a3142', borderRadius: 6 }}>
                <option value="auto">auto</option>
                <option value="cpu">cpu</option>
                <option value="cuda:0">cuda:0</option>
              </select>
            </div>
            <div style={{ width: 200 }}>
              <label className="muted">绑定方案（可选）</label>
              <select value={inferSolution} onChange={(e) => setInferSolution(e.target.value)} style={{ width: '100%', padding: 6, background: '#11151f', color: '#e6e9f0', border: '1px solid #2a3142', borderRadius: 6 }}>
                <option value="">不绑定</option>
                {solutions.map((s) => (
                  <option key={s.id} value={s.id}>{s.name} v{s.version}</option>
                ))}
              </select>
            </div>
          </div>
          <label className="muted">图片（已选 {inferImages.length}）</label>
          <div style={{ maxHeight: 140, overflow: 'auto', border: '1px solid #2a3142', borderRadius: 6, padding: 6 }}>
            {inferFiles.length === 0 && <span className="muted">暂无图片</span>}
            {inferFiles.map((f) => (
              <label key={f.path} style={{ display: 'flex', gap: 6, fontSize: 12, padding: '2px 0', cursor: 'pointer' }}>
                <input type="checkbox" checked={inferImages.includes(f.path)} onChange={() => toggleInferImage(f.path)} />
                <span className="mono" style={{ overflow: 'hidden', textOverflow: 'ellipsis' }}>{f.path}</span>
              </label>
            ))}
          </div>
          <label className="muted">推理参数 JSON</label>
          <Input.TextArea rows={4} value={inferParams} onChange={(e) => setInferParams(e.target.value)} />
          <div style={{ display: 'flex', gap: 8 }}>
            <Button type="primary" loading={inferRunning} onClick={() => void doInfer()}>开始推理</Button>
            <Button onClick={() => setInferOpen(false)}>关闭</Button>
          </div>
          {inferResult && (
            <div>
              <h3 style={{ margin: '8px 0 4px' }}>推理结果 {String(inferResult.run_id || '')}</h3>
              <Table
                size="small"
                pagination={false}
                rowKey="file"
                dataSource={(inferResult.results as Array<Record<string, unknown>>) || []}
                columns={[
                  { title: '文件', dataIndex: 'file', ellipsis: true },
                  { title: '判定', dataIndex: 'verdict', width: 70, render: (v: string) => <Tag color={v === 'NG' ? 'red' : 'green'}>{v}</Tag> },
                  { title: '分数', dataIndex: 'score', width: 70 },
                  { title: '缺陷数', width: 70, render: (_: unknown, r: Record<string, unknown>) => ((r.defects as unknown[]) || []).length },
                ]}
              />
            </div>
          )}
        </div>
      </Modal>

      <Modal open={compareOpen} title="候选方案对比" footer={null} onCancel={() => setCompareOpen(false)} width={760}>
        <Table
          size="small"
          pagination={false}
          rowKey="solution_id"
          dataSource={compareRows}
          columns={[
            { title: '方案', render: (_: unknown, r: { title: string; solution_id: string; version: number }) => `${r.title} (v${r.version})`, ellipsis: true },
            { title: '代价', dataIndex: 'cost', ellipsis: true },
            { title: '风险', dataIndex: 'risk', ellipsis: true },
            { title: '验证方式', dataIndex: 'validation', ellipsis: true },
            { title: '推荐', dataIndex: 'recommended', width: 70, render: (v: boolean) => (v ? <Tag color="green">★ 推荐</Tag> : '') },
          ]}
        />
        <div className="muted" style={{ marginTop: 8 }}>spec.comparison 填 title/cost/risk/validation/recommended</div>
      </Modal>

      <Modal open={createOpen} title="新建方案" okText="创建" onOk={() => void createSolution()} onCancel={() => setCreateOpen(false)} width={620}>
        <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
          <Input placeholder="方案名称" value={name} onChange={(e) => setName(e.target.value)} />
          <Input.TextArea rows={9} value={specText} onChange={(e) => setSpecText(e.target.value)} />
        </div>
      </Modal>

      <Modal open={edit?.action === 'patch' && edit.id === selectedId} title={`修改参数 · 基于 v${edit?.version}`} okText="保存" onOk={() => void doPatch()} onCancel={() => setEdit(null)} width={620}>
        <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
          <Input placeholder="变更原因" value={patchReason} onChange={(e) => setPatchReason(e.target.value)} />
          <Input.TextArea rows={7} value={patchText} onChange={(e) => setPatchText(e.target.value)} />
        </div>
      </Modal>

      <Modal open={edit?.action === 'rollback' && edit.id === selectedId} title={`回滚方案 · 当前 v${edit?.version}`} okText="确认回滚" onOk={() => void doRollback()} onCancel={() => setEdit(null)}>
        <div className="muted" style={{ marginBottom: 8 }}>生成新版本，保留历史</div>
        <Input type="number" value={rollbackVersion} onChange={(e) => setRollbackVersion(parseInt(e.target.value || '1', 10))} />
      </Modal>

      <Modal open={diffOpen} title="版本差异" footer={null} onCancel={() => setDiffOpen(false)} width={620}>
        <div style={{ display: 'flex', gap: 8, marginBottom: 8 }}>
          <Input type="number" value={diffV1} onChange={(e) => setDiffV1(parseInt(e.target.value || '1', 10))} addonBefore="v1" />
          <Input type="number" value={diffV2} onChange={(e) => setDiffV2(parseInt(e.target.value || '2', 10))} addonBefore="v2" />
          <Button type="primary" onClick={() => void doDiff()}>比较</Button>
        </div>
        <pre className="code" style={{ maxHeight: 320 }}>{JSON.stringify(diffChanges, null, 2)}</pre>
      </Modal>
    </div>
  )
}

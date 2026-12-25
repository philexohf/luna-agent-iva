import { useCallback, useEffect, useRef, useState } from 'react'
import { Button, Input, Modal, Popconfirm, Tag, message } from 'antd'
import { endpoints } from '../api/endpoints'

interface Props {
  refreshTick: number
  onRefresh: () => void
  onUnauthorized: () => void
}

interface ModelRow {
  id: string
  name: string
  framework: string
  version: string
  available: boolean
  model_hash: string
  path: string
  labels: string[]
  input_spec: Record<string, unknown>
}

export function ModelsTab({ refreshTick, onRefresh, onUnauthorized }: Props) {
  const [models, setModels] = useState<ModelRow[]>([])
  const [addOpen, setAddOpen] = useState(false)
  const [form, setForm] = useState({ id: '', name: '', framework: 'ultralytics', labels: 'OK,NG', inputSpec: '{"conf":0.25,"iou":0.45,"imgsz":640,"max_det":300}', path: '' })
  const [file, setFile] = useState<File | null>(null)
  const [busy, setBusy] = useState(false)
  const fileRef = useRef<HTMLInputElement | null>(null)

  const handleErr = useCallback((e: unknown) => {
    const err = e as Error & { status?: number }
    if (err.status === 401) onUnauthorized()
    else message.error(err.message || '操作失败')
  }, [onUnauthorized])

  const load = useCallback(async () => {
    try {
      const data = await endpoints.models()
      setModels(data.models)
    } catch (e) {
      handleErr(e)
    }
  }, [handleErr])

  useEffect(() => {
    void load()
  }, [load, refreshTick])

  const openAdd = () => {
    setForm({ id: '', name: '', framework: 'ultralytics', labels: 'crazing,inclusion,pitted_surface,scratches,patches,rolled-in_scale', inputSpec: '{"conf":0.25,"iou":0.45,"imgsz":640,"max_det":300}', path: '' })
    setFile(null)
    setAddOpen(true)
  }

  const changeFramework = (fw: string) => {
    const spec = ['ultralytics', 'yolo', 'yolov8', 'yolov11', 'yolov12'].includes(fw.toLowerCase())
      ? '{"conf":0.25,"iou":0.45,"imgsz":640,"max_det":300}'
      : '{}'
    setForm({ ...form, framework: fw, inputSpec: spec })
  }

  const submit = async () => {
    if (!form.id.trim()) return message.warning('请输入模型 ID')
    let inputSpec: Record<string, unknown> = {}
    try {
      inputSpec = JSON.parse(form.inputSpec || '{}')
    } catch {
      return message.error('模型参数不是合法 JSON')
    }
    setBusy(true)
    try {
      let contentBase64: string | undefined
      let filename = ''
      if (file) {
        const dataUrl = await new Promise<string>((resolve, reject) => {
          const reader = new FileReader()
          reader.onload = () => resolve(String(reader.result || ''))
          reader.onerror = () => reject(new Error('读取文件失败'))
          reader.readAsDataURL(file)
        })
        contentBase64 = dataUrl.includes(',') ? dataUrl.split(',')[1] : dataUrl
        filename = file.name
      }
      if (!contentBase64 && !form.path.trim()) {
        setBusy(false)
        return message.warning('请选择权重文件或填写已有路径')
      }
      const labels = form.labels.split(',').map((x) => x.trim()).filter(Boolean)
      await endpoints.upsertModel({
        id: form.id.trim(),
        name: form.name.trim() || form.id.trim(),
        framework: form.framework.trim(),
        labels,
        input_spec: inputSpec,
        ...(contentBase64 ? { content_base64: contentBase64, filename } : { path: form.path.trim() }),
      })
      message.success('模型已注册')
      setAddOpen(false)
      await load()
      onRefresh()
    } catch (e) {
      handleErr(e)
    } finally {
      setBusy(false)
    }
  }

  const remove = async (modelId: string) => {
    try {
      await endpoints.deleteModel(modelId)
      message.success('模型已移除')
      await load()
      onRefresh()
    } catch (e) {
      handleErr(e)
    }
  }

  return (
    <div>
      <div className="panel-head">
        <h2 style={{ margin: 0 }}>模型管理</h2>
        <div style={{ display: 'flex', gap: 6 }}>
          <Button size="small" onClick={() => void load()}>刷新</Button>
          <Button size="small" type="primary" onClick={openAdd}>注册模型</Button>
        </div>
      </div>
      <div className="muted" style={{ marginBottom: 8 }}>上传 .pt/.pth/.onnx 权重或引用已有路径</div>
      <div className="sol-list">
        {models.length === 0 && <div className="muted">暂无模型</div>}
        {models.map((m) => (
          <div key={m.id} className="sol-item" style={{ cursor: 'default', alignItems: 'flex-start' }}>
            <div style={{ flex: 1, minWidth: 0 }}>
              <div>
                <b>{m.name}</b> <span className="mono muted">({m.id})</span>{' '}
                <Tag color="blue">{m.framework}</Tag>
                <Tag color={m.available ? 'green' : 'red'}>{m.available ? '可用' : '不可用'}</Tag>
              </div>
              <div className="muted mono" style={{ fontSize: 11 }}>hash {String(m.model_hash).slice(0, 16)}…</div>
              {m.labels?.length ? <div className="muted" style={{ fontSize: 11 }}>类别：{m.labels.join(', ')}</div> : null}
              {m.path ? <div className="muted mono" style={{ fontSize: 10, overflow: 'hidden', textOverflow: 'ellipsis' }}>{m.path}</div> : null}
            </div>
            {m.framework !== 'builtin' && (
              <Popconfirm title={`移除模型 ${m.id}？`} onConfirm={() => void remove(m.id)}>
                <Button size="small" danger>删除</Button>
              </Popconfirm>
            )}
          </div>
        ))}
      </div>

      <Modal open={addOpen} title="注册模型" okText="注册" confirmLoading={busy} onOk={() => void submit()} onCancel={() => setAddOpen(false)} width={620}>
        <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
          <div style={{ display: 'flex', gap: 8 }}>
            <div style={{ flex: 1 }}>
              <label className="muted">模型 ID</label>
              <Input value={form.id} onChange={(e) => setForm({ ...form, id: e.target.value })} placeholder="如 my-yolo-defect" />
            </div>
            <div style={{ flex: 1 }}>
              <label className="muted">名称</label>
              <Input value={form.name} onChange={(e) => setForm({ ...form, name: e.target.value })} placeholder="模型显示名称" />
            </div>
          </div>
          <div style={{ display: 'flex', gap: 8, alignItems: 'flex-end' }}>
            <div style={{ width: 160 }}>
              <label className="muted">框架</label>
              <select value={form.framework} onChange={(e) => changeFramework(e.target.value)} style={{ width: '100%', padding: 6, background: '#11151f', color: '#e6e9f0', border: '1px solid #2a3142', borderRadius: 6 }}>
                <option value="ultralytics">ultralytics</option>
                <option value="torch">torch</option>
                <option value="onnx">onnx</option>
                <option value="other">other</option>
              </select>
            </div>
            <div style={{ flex: 1 }}>
              <label className="muted">权重文件</label>
              <input ref={fileRef} type="file" accept=".pt,.pth,.onnx,.bin,.safetensors" onChange={(e) => { setFile(e.target.files?.[0] || null) }} />
            </div>
          </div>
          <div>
            <label className="muted">或填写已有权重路径（相对 data 目录或绝对路径，可选）</label>
            <Input value={form.path} onChange={(e) => setForm({ ...form, path: e.target.value })} placeholder="models/xxx/best.pt" disabled={!!file} />
          </div>
          <div>
            <label className="muted">类别标签（逗号分隔）</label>
            <Input value={form.labels} onChange={(e) => setForm({ ...form, labels: e.target.value })} />
          </div>
          <div>
            <label className="muted">默认参数 / 元数据 JSON</label>
            <Input.TextArea rows={3} value={form.inputSpec} onChange={(e) => setForm({ ...form, inputSpec: e.target.value })} />
          </div>
        </div>
      </Modal>
    </div>
  )
}

import { useEffect, useRef, useState } from 'react'
import { Button, Input, InputNumber, Modal, Progress, Select, message } from 'antd'
import { endpoints } from '../api/endpoints'
import type { Job, TrainingHistory } from '../api/types'

interface Props {
  pid: string
  onError: (e: unknown) => void
  onModels: (items: TrainingHistory['model_details']) => void
}

const methods = [
  { value: 'probe', label: 'MobileNetV3 · 线性分类', epochs: 1 },
  { value: 'finetune', label: 'MobileNetV3 · 分阶段微调', epochs: 8 },
  { value: 'detect', label: 'YOLOv8n · 单类检测', epochs: 20 },
  { value: 'segment', label: 'YOLOv8n · 实例分割', epochs: 12 },
]
const pct = (value: number) => (value * 100).toFixed(1) + '%'

export function TrainingPanel({ pid, onError, onModels }: Props) {
  const [open, setOpen] = useState(false)
  const [method, setMethod] = useState(methods[0])
  const [epochs, setEpochs] = useState<number | null>(1)
  const [busy, setBusy] = useState(false)
  const [path, setPath] = useState('dataset.json')
  const [history, setHistory] = useState<TrainingHistory>()
  const [selected, setSelected] = useState('')
  const [job, setJob] = useState<Job>()
  const [revision, refresh] = useState(0)
  const handlers = useRef({ onModels, onError })
  handlers.current = { onModels, onError }
  const dataset = history?.dataset.find(row => row.id === selected) ?? history?.dataset[0]

  useEffect(() => {
    let active = true
    endpoints.training(pid).then(data => {
      if (!active) return
      setHistory(data)
      handlers.current.onModels(data.model_details)
    }).catch(e => { if (active) handlers.current.onError(e) })
    return () => { active = false }
  }, [pid, revision])

  useEffect(() => {
    if (!job) return
    let active = true
    const timer = setTimeout(async () => {
      try {
        const { job: next } = await endpoints.experimentJob(job.id)
        if (!active) return
        if (['queued', 'running'].includes(next.status)) {
          setJob(next)
          return
        }
        setJob(undefined)
        if (next.status === 'succeeded') message.success('模型训练完成')
        else message.warning(next.error || '训练已停止')
        refresh(n => n + 1)
      } catch (e) {
        if (active) { setJob(undefined); handlers.current.onError(e) }
      }
    }, 1200)
    return () => { active = false; clearTimeout(timer) }
  }, [job])

  function confirm(title: string, content: string, action: () => Promise<void>) {
    Modal.confirm({
      title, content, okText: '确认', cancelText: '取消',
      async onOk() {
        setBusy(true)
        try { await action(); refresh(n => n + 1) }
        catch (e) { onError(e) }
        finally { setBusy(false) }
      },
    })
  }

  return <>
    <Button size="small" onClick={() => { setOpen(true); refresh(n => n + 1) }}>模型训练</Button>
    <Modal title="项目模型训练" open={open} footer={null} width={680} onCancel={() => setOpen(false)}>
      <p>从工作区导入 JSON 清单。训练、验证和测试集各需 OK 与 NG 样本，分组不可重叠。</p>
      <div style={{ display: 'flex', gap: 8 }}>
        <Input value={path} placeholder="工作区相对路径" onChange={e => setPath(e.target.value)} />
        <Button disabled={busy || !path.trim()} onClick={() => confirm('导入数据集？', '将按 ' + path + ' 归档样本并保存版本。', async () => {
          const data = await endpoints.importDataset(pid, path.trim())
          setSelected(data.dataset.id)
        })}>导入清单</Button>
      </div>
      {dataset && <>
        <Select style={{ width: '100%', marginTop: 12 }} value={dataset.id} onChange={setSelected}
          options={history?.dataset.map(d => ({ value: d.id, label: d.name + ' · ' + d.id.slice(8, 20) }))} />
        <p>{Object.entries(dataset.counts).map(([split, c]) =>
          ({ train: '训练', val: '验证', test: '测试' }[split] || split) + ' ' + c.OK + ' OK / ' + c.NG + ' NG').join('　')}</p>
        <div style={{ display: 'flex', gap: 8, marginBottom: 8, alignItems: 'center' }}>
          <Select style={{ flex: 1 }} disabled={busy || !!job} value={method.value} options={methods}
            onChange={value => {
              const next = methods.find(m => m.value === value)!
              setMethod(next)
              setEpochs(next.epochs)
            }} />
          <InputNumber min={1} max={100} precision={0} value={epochs} onChange={setEpochs}
            disabled={busy || !!job || method.value === 'probe'} /> 轮
        </div>
        {['detect', 'segment'].includes(method.value) &&
          <p>所有集合的 NG 图片都需要 polygons。当前训练从随机权重开始。</p>}
        {job ? <>
          <Progress percent={Math.round(job.progress * 100)} />
          {job.message} <Button size="small" onClick={() => endpoints.cancelJob(job.id).catch(onError)}>取消训练</Button>
        </> : <Button type="primary" disabled={!epochs} loading={busy} onClick={() => confirm('开始后台训练？',
          dataset.name + ' · ' + method.label + ' · ' + epochs + ' 轮，将使用本机算力。', async () => {
            setJob((await endpoints.trainDataset(pid, dataset.id, method.value, epochs ?? method.epochs)).job)
          })}>开始训练</Button>}
      </>}
      <h3 style={{ marginTop: 16 }}>训练记录</h3>
      {history?.training.map(row => {
        const test = row.metrics.test
        const model = history.model_details.find(m => m.training_id === row.id)
        return <div key={row.id} className="card" style={{ marginBottom: 8 }}>
          <strong>{history.dataset.find(d => d.id === row.dataset_id)?.name} · {row.dataset_id.slice(8, 20)}</strong>
          <span className="muted">　{row.created_at.replace('T', ' ')} · {methods.find(m => m.value === row.backend)?.label || '线性分类'}{row.backend === 'probe' ? (row.metrics.selected === 'crop' ? '（局部）' : '（整图）') : ''}</span>
          <p>测试准确率 {pct(test.accuracy)} · 召回率 {pct(test.recall)} · 误检 {test.fp} · 漏检 {test.fn}</p>
          {test.box_ap50 != null && <p>框 AP50 {pct(test.box_ap50)}
            {test.mask_ap50 != null && ' · 掩膜 AP50 ' + pct(test.mask_ap50)}</p>}
          {model ? <span>{model.available ? '已注册' : '模型不可用'} · {model.id.slice(0, 20)}</span> :
            <Button size="small" disabled={busy} onClick={() => confirm('注册到当前项目？',
              '注册后可在模型推理中选择，仍需独立验证。', async () => {
                await endpoints.registerTraining(pid, row.id)
                message.success('已注册到当前项目')
              })}>注册模型</Button>}
        </div>
      })}
    </Modal>
  </>
}

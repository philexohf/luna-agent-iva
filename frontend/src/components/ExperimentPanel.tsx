import { useEffect, useState } from 'react'
import { Button, Input, Modal, Progress, Select, Table, Tag, message } from 'antd'
import { endpoints } from '../api/endpoints'
import type { Experiment, Job } from '../api/types'

interface Props {
  sid: string
  version: number
  onError: (error: unknown) => void
  onApplied: () => void
}

type Trial = Experiment['rows'][number]
const percent = (n: number | null) => n === null ? '—' : (n * 100).toFixed(1) + '%'
const changes = (row: Trial) => Object.entries(row.changes).map(([k, v]) => k + ' = ' + v).join('，')

export function ExperimentPanel({ sid, version, onError, onApplied }: Props) {
  const [open, setOpen] = useState(false)
  const [busy, setBusy] = useState(false)
  const [job, setJob] = useState<Job | null>(null)
  const [history, setHistory] = useState<Experiment[]>([])
  const [selected, setSelected] = useState('')
  const [custom, setCustom] = useState('')
  const [revision, setRevision] = useState(0)
  const report = history.find(e => e.id === selected) ?? history[0]
  const best = report?.rows.find(r => r.index === report.recommended)

  useEffect(() => {
    if (!open) return
    let active = true
    setBusy(true)
    endpoints.experiments(sid).then(data => {
      if (!active) return
      setHistory(data.experiments)
      setJob(data.active)
    }).catch(e => { if (active) onError(e) }).finally(() => { if (active) setBusy(false) })
    return () => { active = false }
  }, [sid, open, revision, onError])

  useEffect(() => {
    if (!open || !job) return
    let active = true
    const timer = setTimeout(async () => {
      try {
        const { job: next } = await endpoints.experimentJob(job.id)
        if (!active) return
        if (['queued', 'running'].includes(next.status)) {
          setJob(next)
          return
        }
        if (next.status === 'failed') message.error(next.error || '实验失败')
        if (next.status === 'cancelled') message.info('实验已取消')
        setSelected('')
        setJob(null)
        setRevision(n => n + 1)
      } catch (error) {
        if (active) { setJob(null); onError(error) }
      }
    }, 1000)
    return () => { active = false; clearTimeout(timer) }
  }, [job, open, onError])

  function start() {
    let patches: unknown[] | undefined
    if (custom.trim()) {
      try {
        patches = JSON.parse(custom)
        if (!Array.isArray(patches) || !patches.length || patches.length > 8) throw new Error()
      } catch {
        message.error('请填写含 1 至 8 组参数的 JSON 数组，或留空自动生成')
        return
      }
    }
    Modal.confirm({
      title: '在完整回归集上批量试跑？',
      content: '将运行 v' + version + ' 和' + (patches ? ' ' + patches.length + ' 组候选' : '自动生成的候选') + '，保留运行及评估记录。当前方案不会被修改。',
      okText: '开始实验', cancelText: '取消',
      async onOk() {
        setBusy(true)
        try { setJob((await endpoints.startExperiment(sid, version, patches)).job) }
        catch (e) { onError(e) }
        finally { setBusy(false) }
      },
    })
  }

  function adopt() {
    if (!best) return
    Modal.confirm({
      title: '采用推荐参数并生成新版本？',
      content: changes(best) + '。新版本需要重新试跑并通过部署检查。',
      okText: '确认采用', cancelText: '取消',
      async onOk() {
        setBusy(true)
        try {
          const data = await endpoints.adoptExperiment(sid, report.id)
          message.success('已生成 v' + data.version.version + '，请重新试跑')
          setOpen(false)
          onApplied()
        } catch (e) { onError(e) }
        finally { setBusy(false) }
      },
    })
  }

  return <>
    <Button size="small" onClick={() => setOpen(true)}>参数实验</Button>
    <Modal title={'参数实验 · v' + version} open={open} width={780} footer={null} onCancel={() => setOpen(false)}>
      <p>留空自动搜索，或填写最多 8 组参数补丁。每组都从当前版本开始。</p>
      <Input.TextArea rows={2} disabled={busy || !!job} value={custom} onChange={e => setCustom(e.target.value)}
        placeholder={'例如 [{"min_area":8},{"min_area":32}]，YOLO 可使用 [{"conf":0.35}]'} />
      <div style={{ marginBlock: 12 }}>
        {job ? <>
          <Progress percent={Math.round(job.progress * 100)} />
          {job.message || '排队中'} <Button size="small" onClick={() => endpoints.cancelJob(job.id).catch(onError)}>取消实验</Button>
        </> : <Button type="primary" loading={busy} onClick={start}>开始实验</Button>}
      </div>
      {report && <>
        <Select style={{ width: '100%' }} value={report.id} onChange={setSelected}
          options={history.map(e => ({ value: e.id, label: e.created_at.slice(0, 19).replace('T', ' ') +
            ' · v' + e.context.version + ' · ' + e.context.model_id + ' · ' + e.context.size + ' 张 · ' + e.id.slice(4, 12) }))} />
        <p>{report.note}。按漏检、误检升序排列。调参结果需用独立样本复核。</p>
        <Table<Trial> size="small" pagination={false} rowKey="run_id" dataSource={report.rows}
          columns={[
            { title: '参数变化', render: (_, r) => <span title={r.run_id}>
              {r.index === 0 ? <Tag>基线</Tag> : changes(r)}
              {r.index === report.recommended && <Tag color="green">推荐</Tag>}
            </span> },
            { title: '漏检', dataIndex: 'fn' }, { title: '误检', dataIndex: 'fp' },
            { title: '准确率', dataIndex: 'accuracy', render: percent },
            { title: '召回率', dataIndex: 'recall', render: percent },
          ]} />
        {best && <Button style={{ marginTop: 12 }} disabled={busy || !!job || version !== report.context.version}
          onClick={adopt}>{version === report.context.version ? '采用推荐参数' : '方案版本已变化'}</Button>}
      </>}
    </Modal>
  </>
}

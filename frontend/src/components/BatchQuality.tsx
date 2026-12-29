import { useState } from 'react'
import { Button } from 'antd'
import { Strategy } from './Strategy'
import { endpoints } from '../api/endpoints'
import type { BatchProfile, BatchReport, RunRecord } from '../api/types'

type Props = { current: RunRecord; runs: RunRecord[]; onError: (e: unknown) => void }

const metrics = [
  ['median_gray', '平均灰度的中位数', false],
  ['bright_fraction', '平均亮像素占比', true],
  ['dark_fraction', '平均暗像素占比', true],
  ['highlight_rate', '含局部高亮的图片比例', true],
  ['median_focus', '边缘清晰度中位数', false],
  ['predicted_ng_rate', '预测 NG 比例', true],
  ['fpr', '误检率（已标注 OK）', true],
  ['fnr', '漏检率（已标注 NG）', true],
] as const

function format(value: number | null, rate: boolean, change = false) {
  if (value == null) return '—'
  const suffix = rate ? (change ? ' 个百分点' : '%') : ''
  return (change && value > 0 ? '+' : '') + (rate ? (value * 100).toFixed(2) : value) + suffix
}

function coverage(p: BatchProfile) {
  return '共 ' + p.total + ' 张，去重后 ' + p.unique + ' 张，回归标注覆盖 ' +
    format(p.coverage, true) + '（OK ' + p.labeled_ok + ' / NG ' + p.labeled_ng +
    '），成像抽样 ' + p.sampled + ' 张，清晰度有效 ' + p.focus_count + ' 张'
}

export function BatchQuality({ current, runs, onError }: Props) {
  const [baseline, setBaseline] = useState('')
  const [report, setReport] = useState<BatchReport>()
  const [busy, setBusy] = useState(false)
  const options = runs.filter(r => r.id !== current.id && r.project_id === current.project_id && r.status === 'succeeded')

  async function analyze() {
    setBusy(true)
    setReport(undefined)
    try {
      setReport(await endpoints.batchQuality(current.id, baseline))
    } catch (e) {
      onError(e)
    } finally {
      setBusy(false)
    }
  }

  return <section style={{ marginBlock: 16 }}>
    <strong>批次质量与成像变化</strong>
    <div style={{ display: 'flex', gap: 8, marginBlock: 8 }}>
      <select aria-label="对照运行" disabled={busy} style={{ flex: 1, minWidth: 0 }} value={baseline}
        onChange={e => { setBaseline(e.target.value); setReport(undefined) }}>
        <option value="">仅分析当前批次</option>
        {options.map(r => <option key={r.id} value={r.id}>
          {r.started_at.slice(0, 19).replace('T', ' ')} · {r.id} · {r.results.length} 张
        </option>)}
      </select>
      <Button loading={busy} onClick={analyze}>{baseline ? '对比两批' : '分析本批'}</Button>
    </div>
    {report && <>
      <Strategy steps={report.strategy} />
      {report.baseline && <div>对照 · {coverage(report.baseline)}</div>}
      <div>当前 · {coverage(report.current)}</div>
      {report.comparison && <p>灰度分布距离 {report.comparison.gray_tv}（0–1，越大差异越大）</p>}
      <table style={{ width: '100%', textAlign: 'left', marginBlock: 8 }}>
        <thead><tr><th>指标</th>{report.baseline && <th>对照</th>}<th>当前</th>{report.comparison && <th>当前减对照</th>}</tr></thead>
        <tbody>{metrics.map(([key, label, rate]) => <tr key={key}>
          <td>{label}</td>
          {report.baseline && <td>{format(report.baseline[key], rate)}</td>}
          <td>{format(report.current[key], rate)}</td>
          {report.comparison && <td>{format(report.comparison.delta[key], rate, true)}</td>}
        </tr>)}</tbody>
      </table>
      {report.warnings.map(w => <div key={w}>{w}</div>)}
      <div className="muted">— 表示无法计算或不宜比较。分布差异仅供排查，请结合同工况样本复核。</div>
    </>}
  </section>
}

import { useEffect, useState } from 'react'
import { Checkbox, Modal, Spin } from 'antd'
import { loadInspection, type ReviewTarget } from '../api/inspection'
import type { SampleInspection } from '../api/types'

export function SampleReview({ target, close }: { target: ReviewTarget; close: () => void }) {
  const [data, setData] = useState<{ results: SampleInspection[]; url: string }>()
  const [error, setError] = useState('')
  const [boxes, setBoxes] = useState(true)
  useEffect(() => {
    const controller = new AbortController()
    let url: string | undefined
    loadInspection(target, controller.signal).then(({ results, blob }) => {
      if (controller.signal.aborted) return
      url = URL.createObjectURL(blob)
      setData({ results, url })
    }).catch(e => { if (!controller.signal.aborted) setError(e.message) })
    return () => {
      controller.abort()
      if (url) URL.revokeObjectURL(url)
    }
  }, [target])
  const first = data?.results[0]
  return <Modal open title="样本复核" width={target.candidate ? 960 : 620} footer={null} onCancel={close}>
    <strong style={{ overflowWrap: 'anywhere' }}>{target.file}</strong>
    {error ? <p role="alert">{error}</p> : first && data ? <>
      <p>{first.width} × {first.height} 像素 · 灰度范围 {first.gray_range.join('–')} · 平均灰度 {first.gray_mean}</p>
      {first.orientation === 1
        ? <Checkbox checked={boxes} onChange={e => setBoxes(e.target.checked)}>显示预测框</Checkbox>
        : <p>图片含方向标记，为避免坐标错位，仅列出预测框数据。</p>}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(min(100%, 320px), 1fr))', gap: 16 }}>
        {data.results.map((r, i) => <section key={r.run_id}>
          <p><strong>{target.candidate ? (i ? '候选' : '基线') : '当前方案'} · {r.verdict}</strong> · 得分 {r.score}</p>
          <div style={{ position: 'relative' }}>
            <img src={data.url} alt={target.file} onError={() => setError('无法显示原始样本')}
              style={{ display: 'block', width: '100%' }} />
            {boxes && first.orientation === 1 && <svg viewBox={'0 0 ' + r.width + ' ' + r.height}
              style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', pointerEvents: 'none' }}>
              {r.regions.map(({ bbox: [x, y, w, h] }, n) =>
                <rect key={n} x={x} y={y} width={w} height={h} fill="none" stroke="#ff4d4f"
                  strokeWidth={3} vectorEffect="non-scaling-stroke" />)}
            </svg>}
          </div>
          {!r.region_count ? <p>没有预测框，无法据此定位缺陷。</p> :
            <details><summary>预测区域 {r.region_count} 个（按得分展示前 20 个）</summary>
              <p>坐标为左上角 x、y、宽、高，单位为像素。</p>
              {r.regions.map((box, n) => <div key={n}>{box.type} · {box.score} · [{box.bbox.join(', ')}]</div>)}
            </details>}
          <div className="mono" style={{ overflowWrap: 'anywhere' }}>{r.run_id}</div>
        </section>)}
      </div>
      <p className="muted">预测框仅表示模型关注的区域，请结合原图和人工标注复核。</p>
    </> : <p><Spin /></p>}
  </Modal>
}

import { useContext, useEffect, useRef, useState } from 'react'
import { imagingSummary, ReviewContext, reviewImage, reviewPrompt } from '../lib/reviewDraft'
import { Button, Checkbox, Modal, Spin, message } from 'antd'
import { loadInspection, type ReviewTarget } from '../api/inspection'
import type { SampleInspection } from '../api/types'

export function SampleReview({ target, close }: { target: ReviewTarget; close: (drafted?: boolean) => void }) {
  const composer = useContext(ReviewContext)
  const original = useRef<HTMLImageElement>(null)
  const [data, setData] = useState<{ results: SampleInspection[]; url: string }>()
  const [error, setError] = useState('')
  const [boxes, setBoxes] = useState(true)
  const [highlights, setHighlights] = useState(true)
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
  const quality = first?.image_quality
  const patch = quality?.highlight?.bbox
  function draft() {
    if (!composer?.current || !original.current || !data) return
    try {
      composer.current(reviewPrompt(data.results, target), reviewImage(original.current))
      close(true)
      message.success('图片和复核问题已放入聊天框，请检查后发送')
    } catch (e) {
      message.warning(e instanceof Error ? e.message : '无法准备复核草稿')
    }
  }
  return <Modal open title="样本复核" width={target.candidate ? 960 : 620} footer={null} onCancel={() => close()}>
    <strong style={{ overflowWrap: 'anywhere' }}>{target.file}</strong>
    {error ? <p role="alert">{error}</p> : first && data ? <>
      <p>{first.width} × {first.height} 像素 · 灰度范围 {first.gray_range.join('–')} · 平均灰度 {first.gray_mean}</p>
      {quality && <section aria-label="成像分析">
        <p>{imagingSummary(quality)}</p>
        {quality.hints.map(hint => <div key={hint}>{hint}</div>)}
        <p className="muted">仅供同工况对照，成像线索不参与缺陷判定。</p>
      </section>}
      {first.orientation === 1
        ? <>
          <Checkbox checked={boxes} onChange={e => setBoxes(e.target.checked)}>预测框（红色实线）</Checkbox>
          {patch && <Checkbox checked={highlights} onChange={e => setHighlights(e.target.checked)}>高亮区（蓝色虚线）</Checkbox>}
        </>
        : <p>图片含方向标记，为避免坐标错位，不叠加区域框。</p>}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(min(100%, 320px), 1fr))', gap: 16 }}>
        {data.results.map((r, i) => <section key={r.run_id}>
          <p><strong>{target.candidate ? (i ? '候选' : '基线') : '当前方案'} · {r.verdict}</strong> · 得分 {r.score}</p>
          <div style={{ position: 'relative' }}>
            <img ref={i === 0 ? original : undefined} src={data.url} alt={target.file} onError={() => setError('无法显示原始样本')}
              style={{ display: 'block', width: '100%' }} />
            {first.orientation === 1 && <svg viewBox={'0 0 ' + r.width + ' ' + r.height}
              style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', pointerEvents: 'none' }}>
              {boxes && r.regions.map(({ bbox: [x, y, w, h] }, n) =>
                <rect key={n} x={x} y={y} width={w} height={h} fill="none" stroke="#ff4d4f"
                  strokeWidth={3} vectorEffect="non-scaling-stroke" />)}
              {highlights && patch && <rect x={patch[0]} y={patch[1]} width={patch[2]} height={patch[3]}
                fill="none" stroke="#1677ff" strokeDasharray="6 4" strokeWidth={2} vectorEffect="non-scaling-stroke" />}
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
      {first.orientation !== 1 ? <p>请核对图片方向后手动附图，避免预测框坐标错位。</p> :
        composer ? <>
          <Button type="primary" onClick={draft}>附图到聊天框，请露娜复核</Button>
          <p className="muted">仅生成草稿。点击聊天框的发送后，图片和检测信息会发给当前模型。请先检查画面中的敏感信息。</p>
        </> : <p>切换到多模态模型后可附图复核。</p>}
    </> : <p><Spin /></p>}
  </Modal>
}

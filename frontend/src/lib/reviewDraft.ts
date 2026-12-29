import { createContext, type RefObject } from 'react'
import type { ReviewTarget } from '../api/inspection'
import type { ImageQuality, SampleInspection } from '../api/types'

export type ReviewComposer = (prompt: string, image: string) => void
export const ReviewContext = createContext<RefObject<ReviewComposer> | null>(null)

export function imagingSummary(q: ImageQuality) {
  const percent = (n: number) => (n * 100).toFixed(1) + '%'
  const focus = q.focus === null ? '清晰度无法判断' : '边缘清晰度指标 ' + q.focus
  return ['暗像素 ' + percent(q.dark_fraction), '亮像素 ' + percent(q.bright_fraction),
    focus + '（分析尺寸 ' + q.analysis_size.join(' × ') + '）',
    ...(q.highlight ? ['最大高亮区占比 ' + percent(q.highlight.fraction)] : []),
  ].join(' · ')
}

export function reviewPrompt(results: SampleInspection[], target: ReviewTarget) {
  const first = results[0]
  // A fixed sample matches the candidate verdict, an introduced error matched the baseline.
  const expected = target.expected ?? (target.change === 'fixed' ? results[1]?.verdict
    : target.change === 'introduced' ? first.verdict : undefined)
  const lines = [
    '请直接观察这张工业检测样本，先描述可见证据和大致位置，再对照检测结果。请区分观察事实和可能原因，提出人工复核建议。证据不足时说明局限，不要修改方案。',
    '样本尺寸 ' + first.width + ' × ' + first.height + (expected ? '，人工标注 ' + expected : '') + '。预测框按左上角 x、y、宽、高记录，单位为像素。',
  ]
  const quality = first.image_quality
  if (quality) {
    lines.push('本地成像统计：' + imagingSummary(quality))
    if (quality.hints.length) lines.push('待核实线索（不代表缺陷或根因）：' + quality.hints.join('；'))
  }
  results.forEach((r, i) => {
    const name = results.length === 1 ? '当前方案' : i ? '候选' : '基线'
    const boxes = r.regions.map(b => [b.type, b.bbox, b.score])
    lines.push(name + ' ' + r.run_id + ' 判定 ' + r.verdict + '，得分 ' + r.score +
      '，预测框 ' + r.region_count + ' 个' + (boxes.length ? '（最多列出前 20 个）' + JSON.stringify(boxes) : '。'))
  })
  return lines.join('\n')
}

// Re-encode only visible pixels. Preserve subtle defects and omit source EXIF/GPS.
export function reviewImage(img: HTMLImageElement) {
  if (!img.naturalWidth || !img.naturalHeight) throw new Error('请等待原图加载完成')
  const canvas = document.createElement('canvas')
  canvas.width = img.naturalWidth
  canvas.height = img.naturalHeight
  const context = canvas.getContext('2d')
  if (!context) throw new Error('无法准备复核图片')
  context.drawImage(img, 0, 0)
  const image = canvas.toDataURL('image/png')
  if (!image.startsWith('data:image/png;base64,') || image.length > 8_000_000)
    throw new Error('原尺寸图片超出聊天限制，请裁剪关键区域后手动附图')
  return image
}

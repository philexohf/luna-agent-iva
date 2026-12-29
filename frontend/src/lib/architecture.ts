// All model-provided strings are text nodes. Geometry and paint are local.
const tones = {
  blue: ['#ecf5ff', '#75a7dc', '#192f46', '#47749e'],
  amber: ['#fff6e6', '#d4a354', '#392e20', '#ac824a'],
  violet: ['#f4efff', '#a18ad8', '#302748', '#8971bb'],
  green: ['#e8f8ef', '#64ab89', '#163529', '#478b6d'],
  teal: ['#e6f7f7', '#5ba6a7', '#153338', '#428689'],
  gray: ['#f4f6f9', '#a8b3c4', '#252a32', '#556070'],
  red: ['#fff0f0', '#dd8383', '#40242b', '#b9616c'],
}
type Tone = keyof typeof tones
const defaults: Tone[] = ['blue', 'violet', 'green', 'teal', 'gray']
const font = '"Segoe UI","Microsoft YaHei",sans-serif'

function label(value: unknown, limit: number, field = '模块标题') {
  if (typeof value !== 'string' || !value.trim()) throw new Error(field + '需要非空文字')
  if (value.length > limit) throw new Error(`${field}超过 ${limit} 字符`)
  return value.trim().replace(/\s+/g, ' ')
}

function box(value: unknown, fallback: Tone) {
  if (typeof value === 'string') return { title: label(value, 48), detail: '', tone: fallback }
  if (!value || typeof value !== 'object' || !('title' in value)) throw new Error('缺少模块标题')
  const tone = 'tone' in value ? value.tone : fallback
  if (typeof tone !== 'string' || !Object.hasOwn(tones, tone)) throw new Error('未知配色')
  return { title: label(value.title, 48), detail: 'detail' in value ? label(value.detail, 160, '模块说明') : '', tone: tone as Tone }
}

export function parseArchitecture(source: string) {
  if (source.length > 10000) throw new Error('架构图过大')
  const data = JSON.parse(source)
  if (!Array.isArray(data?.layers) || !data.layers.length || data.layers.length > 10) throw new Error('需要 1–10 层')
  const layers = (data.layers as unknown[]).map((layer: unknown, i: number) => {
    if (!layer || typeof layer !== 'object' || !('nodes' in layer) || !Array.isArray(layer.nodes)
      || !layer.nodes.length || layer.nodes.length > 4) throw new Error(`第 ${i + 1} 层需要 1–4 个模块`)
    return {
      nodes: layer.nodes.map((node: unknown) => box(node, defaults[i] ?? 'gray')),
      note: 'note' in layer ? box(layer.note, 'gray') : undefined,
    }
  })
  let feedback: { from: number; to: number; label: string } | undefined
  if (data.feedback !== undefined) {
    const { from, to, label: caption } = data.feedback ?? {}
    if (!Number.isInteger(from) || !Number.isInteger(to) || from > layers.length || to < 1 || from <= to)
      throw new Error('回路应指向上方层级')
    if (caption != null && typeof caption !== 'string') throw new Error('回路说明需要文字')
    feedback = { from, to, label: caption?.trim().replace(/\s+/g, ' ') || '反馈' }
  }
  return { title: label(data.title, 60, '图名'), layers, feedback }
}

export function architectureSvg(source: string, light: boolean) {
  const { title, layers, feedback } = parseArchitecture(source)
  const ctx = document.createElement('canvas').getContext('2d')!
  const background = light ? '#ffffff' : '#191a1c'
  const ink = light ? '#152538' : '#eef3fa'
  const muted = light ? '#415268' : '#c1cbd8'
  const line = light ? '#74849a' : '#95a4ba'
  const left = feedback ? 68 : 24
  const main = 720
  const sidebar = layers.some(row => row.note) ? 232 : 0
  const width = left + main + sidebar + 24
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg')
  svg.setAttribute('font-family', font)
  function add(tag: string, attrs: Record<string, string | number>, text?: string) {
    const el = document.createElementNS(svg.namespaceURI, tag)
    for (const [key, value] of Object.entries(attrs)) el.setAttribute(key, String(value))
    if (text) el.textContent = text
    svg.append(el)
    return el
  }
  const bg = add('rect', { width, fill: background })
  function wrap(value: string, available: number, size: number, weight: number) {
    ctx.font = weight + ' ' + size + 'px ' + font
    const lines: string[] = []
    let current = ''
    for (const char of value) {
      if (current && ctx.measureText(current + char).width > available) {
        lines.push(current)
        current = ''
      }
      current += char
    }
    if (current) lines.push(current)
    return lines
  }
  function write(x: number, y: number, text: string, size: number, bold = false) {
    return add('text', { x, y, 'text-anchor': 'middle', 'font-size': size, 'font-weight': bold ? 600 : 400,
      fill: bold ? ink : muted }, text)
  }
  function path(d: string, dashed = false) {
    add('path', { d, stroke: line, fill: 'none', 'stroke-width': 1.8, 'stroke-dasharray': dashed ? '5 5' : 'none' })
  }
  let y = 41
  for (const text of wrap(title, width - 64, 24, 600)) {
    write(width / 2, y, text, 24, true)
    y += 32
  }
  const rows = layers.map(({ nodes, note }) => {
    const w = (main - 12 * (nodes.length - 1)) / nodes.length
    const centers = nodes.map((_, i) => left + i * (w + 12) + w / 2)
    function prepare(node: ReturnType<typeof box>, x: number, size: number) {
      const head = wrap(node.title, size - 24, 18, 600)
      const detail = wrap(node.detail, size - 24, 16, 400)
      const height = head.length * 25 + detail.length * 22 + (detail.length ? 5 : 0)
      return { x, size, head, detail, height, tone: node.tone }
    }
    const blocks = nodes.map((node, i) => prepare(node, centers[i], w))
    if (note) blocks.push(prepare(note, left + main + 124, 216))
    const h = Math.max(64, ...blocks.map(b => b.height + 28))
    for (const b of blocks) {
      const palette = tones[b.tone]
      add('rect', { x: b.x - b.size / 2, y, width: b.size, height: h, rx: 11,
        fill: palette[light ? 0 : 2], stroke: palette[light ? 1 : 3], 'stroke-width': 1.6,
        'stroke-dasharray': b.tone === 'red' ? '6 4' : 'none' })
      const top = y + (h - b.height) / 2
      b.head.forEach((s, i) => write(b.x, top + 19 + i * 25, s, 18, true))
      b.detail.forEach((s, i) => write(b.x, top + b.head.length * 25 + 22 + i * 22, s, 16))
    }
    const row = { top: y, bottom: y + h, mid: y + h / 2, centers }
    y += h + 32
    return row
  })
  // A common rail represents layer-level flow, not pairwise dependencies.
  rows.slice(1).forEach((row, i) => {
    const prev = rows[i]
    const rail = prev.bottom + 16
    const xs = [...prev.centers, ...row.centers]
    path(`M${Math.min(...xs)} ${rail}H${Math.max(...xs)}`)
    for (const x of prev.centers) path(`M${x} ${prev.bottom}V${rail}`)
    for (const x of row.centers) {
      path(`M${x} ${rail}V${row.top - 7}`)
      add('path', { d: `M${x - 5} ${row.top - 9}h10l-5 8Z`, fill: line })
    }
  })
  if (feedback) {
    const start = rows[feedback.from - 1].mid
    const end = rows[feedback.to - 1].mid
    path(`M${left} ${start}H42V${end}H${left - 7}`, true)
    add('path', { d: `M${left - 9} ${end - 5}v10l8 -5Z`, fill: line })
    const mid = (start + end) / 2
    ctx.font = '400 15px ' + font
    const useFooter = feedback.label.length > 12 || ctx.measureText(feedback.label).width > start - end - 10
    const caption = write(28, mid, useFooter ? '反馈' : feedback.label, 15)
    caption.setAttribute('transform', `rotate(-90 28 ${mid})`)
    if (useFooter) {
      const note = `反馈（第 ${feedback.from} 层 → 第 ${feedback.to} 层）  ${feedback.label}`
      for (const text of wrap(note, width - 64, 16, 400)) {
        write(width / 2, y + 3, text, 16)
        y += 24
      }
      y += 8
    }
  }
  const height = y - 8
  if (height > 4800) throw new Error('请拆分架构图')
  bg.setAttribute('height', String(height))
  svg.setAttribute('width', String(width))
  svg.setAttribute('height', String(height))
  svg.setAttribute('viewBox', `0 0 ${width} ${height}`)
  return { svg: new XMLSerializer().serializeToString(svg), width, height, background }
}

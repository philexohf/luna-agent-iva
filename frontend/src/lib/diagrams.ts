import DOMPurify from 'dompurify'
import { marked } from 'marked'
import { architectureSvg } from './architecture'

type Part = { kind: 'markdown' | 'diagram' | 'architecture' | 'pending'; text: string }

export function messageParts(content: string): Part[] {
  if (!/^[ \t]*(?:\x60{3,}|~{3,})\s*(?:mermaid|luna-diagram)\b/im.test(content)) return [{ kind: 'markdown', text: content }]
  const parts: Part[] = []
  let md = ''
  for (const token of marked.lexer(content)) {
    if (token.type !== 'code' || !['mermaid', 'luna-diagram'].includes(token.lang?.trim().toLowerCase() ?? '')) {
      md += token.raw
      continue
    }
    if (md.trim()) parts.push({ kind: 'markdown', text: md })
    md = ''
    const fence = token.raw.trimStart().match(/^(\x60{3,}|~{3,})/)?.[0]
    const last = token.raw.trimEnd().split('\n').at(-1)?.trim() ?? ''
    const closed = fence && last.startsWith(fence) && /^(`+|~+)$/.test(last)
    const kind = token.lang?.trim().toLowerCase() === 'luna-diagram' ? 'architecture' : 'diagram'
    parts.push({ kind: closed ? kind : 'pending', text: token.text })
  }
  if (md.trim()) parts.push({ kind: 'markdown', text: md })
  return parts
}

export function checkDiagram(text: string) {
  if (text.length > 8000 || text.split('\n').length > 140) throw new Error('图过大，请拆成几张子图')
  if (!/^\s*(?:(?:graph|flowchart)\s+(?:TB|TD|BT|LR|RL)|sequenceDiagram|stateDiagram-v2)\b/i.test(text)) {
    throw new Error('支持流程图、时序图和状态图')
  }
  if (/%%\s*\{|(?:^|[;\n])\s*(?:click|link|links|style|classDef|linkStyle|href|callback)\b|<\s*\/?\s*[a-z]|url\s*\(|(?:javascript|https?|data)\s*:|@\s*\{/i.test(text)) {
    throw new Error('请移除链接、样式、HTML 或配置指令')
  }
}

let sequence = 0
let renderer: Promise<typeof import('mermaid').default> | undefined

function getRenderer() {
  return renderer ??= import('mermaid').then(({ default: mermaid }) => {
    mermaid.initialize({
      startOnLoad: false, securityLevel: 'strict', suppressErrorRendering: true,
      maxTextSize: 8000, maxEdges: 100, htmlLabels: false,
      theme: 'base', fontFamily: '"Segoe UI", "Microsoft YaHei", sans-serif',
      themeVariables: { fontSize: '15px', primaryColor: '#212c3a', primaryTextColor: '#e2e8f0',
        primaryBorderColor: '#557696', lineColor: '#94a3b8', background: '#191a1c',
        edgeLabelBackground: '#191a1c', clusterBkg: '#1e2229', clusterBorder: '#404854' },
      flowchart: { htmlLabels: false, padding: 14, curve: 'basis', nodeSpacing: 32, rankSpacing: 46,
        diagramPadding: 20, useMaxWidth: false, wrappingWidth: 210 },
    })
    return mermaid
  })
}

export type Diagram = { url: string; width: number; height: number; background: string }

export async function renderDiagram(text: string, light: boolean, architecture = false): Promise<Diagram> {
  if (architecture) {
    const { svg, ...dimensions } = architectureSvg(text, light)
    const url = URL.createObjectURL(new Blob([svg], { type: 'image/svg+xml' }))
    return { url, ...dimensions }
  }
  checkDiagram(text)
  const mermaid = await getRenderer()
  const id = 'lunaDiagram' + ++sequence
  const host = document.createElement('div')
  host.style.cssText = 'position:fixed;left:-100000px;top:0;visibility:hidden;pointer-events:none'
  document.body.append(host)
  try {
    const { svg } = await mermaid.render(id, text, host)
    const clean = DOMPurify.sanitize(svg, {
      USE_PROFILES: { svg: true, svgFilters: true },
      FORBID_TAGS: ['foreignObject', 'script', 'image', 'a', 'animate', 'set', 'use'],
      FORBID_ATTR: ['href', 'xlink:href'],
    })
    const doc = new DOMParser().parseFromString(clean, 'image/svg+xml')
    const root = doc.documentElement
    const [, , w, h] = (root.getAttribute('viewBox') ?? '').split(/[\s,]+/).map(Number)
    if (root.localName !== 'svg' || !(w > 0 && h > 0 && w <= 16000 && h <= 16000)) throw new Error('图形尺寸异常')
    const width = Math.ceil(w)
    const height = Math.ceil(h)
    root.setAttribute('width', String(width))
    root.setAttribute('height', String(height))
    root.removeAttribute('style')
    const background = light ? '#ffffff' : '#191a1c'
    const ink = light ? '#1f2937' : '#e2e8f0'
    const line = light ? '#64748b' : '#929ba9'
    const style = doc.createElementNS('http://www.w3.org/2000/svg', 'style')
    style.textContent = `
      #${id} {background:${background};}
      #${id} text, #${id} tspan { fill:${ink} !important; font-family:"Segoe UI","Microsoft YaHei",sans-serif !important; }
      #${id} .flowchart-link, #${id} .transition, #${id} .messageLine0, #${id} .messageLine1, #${id} .actor-line {stroke:${line} !important;stroke-width:1.6px;}
      #${id} marker path {fill:${line} !important;stroke:${line} !important;}
      #${id} .edgeLabel rect, #${id} .labelBkg {fill:${background} !important;opacity:1 !important;}
      #${id} .cluster rect {fill:${light ? "#f8fafc" : "#202327"} !important; stroke:${light ? "#cbd5e1" : "#464c54"} !important;rx:14px;}
      #${id} .node rect, #${id} rect.actor {rx:9px;ry:9px;}
      #${id} .node .label-container, #${id} rect.actor, #${id} .statediagram-state rect {fill:${light ? "#edf5ff" : "#192f46"} !important;stroke:${light ? "#84acd5" : "#49769f"} !important;}
      #${id} .node polygon.label-container, #${id} .node.risk .label-container {fill:${light ? "#fff5df" : "#403022"} !important;stroke:#b5864c !important;}
      #${id} .node.review .label-container {fill:${light ? "#f3eeff" : "#32294b"} !important;stroke:#8d79c5 !important;}
      #${id} .node.success .label-container {fill:${light ? "#e1f7f0" : "#143b33"} !important;stroke:#429985 !important;}
    `
    root.appendChild(style)
    const blob = new Blob([new XMLSerializer().serializeToString(root)], { type: 'image/svg+xml' })
    return { url: URL.createObjectURL(blob), width, height, background }
  } finally {
    host.remove()
  }
}

export async function downloadDiagram(diagram: Diagram, format: 'png' | 'svg' = 'png') {
  const link = document.createElement('a')
  link.download = 'luna-diagram.' + format
  if (format === 'svg') {
    link.href = diagram.url
    link.click()
    return
  }
  const img = new Image()
  img.src = diagram.url
  await img.decode()
  const scale = Math.min(3, 6000 / Math.max(diagram.width, diagram.height),
    Math.sqrt(16_000_000 / (diagram.width * diagram.height)))
  const canvas = document.createElement('canvas')
  canvas.width = Math.ceil(diagram.width * scale)
  canvas.height = Math.ceil(diagram.height * scale)
  const context = canvas.getContext('2d')
  if (!context) throw new Error()
  context.fillStyle = diagram.background
  context.fillRect(0, 0, canvas.width, canvas.height)
  context.drawImage(img, 0, 0, canvas.width, canvas.height)
  const blob = await new Promise<Blob | null>(resolve => canvas.toBlob(resolve, 'image/png'))
  if (!blob) throw new Error()
  link.href = URL.createObjectURL(blob)
  link.click()
  setTimeout(() => URL.revokeObjectURL(link.href), 30000)
}

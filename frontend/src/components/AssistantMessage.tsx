import { memo, useEffect, useRef, useState } from 'react'
import { message } from 'antd'
import { renderMarkdownHtml } from '../lib/markdown'
import { downloadDiagram, messageParts, renderDiagram, type Diagram } from '../lib/diagrams'
import './diagrams.css'

function DiagramCard({ text, architecture }: { text: string; architecture: boolean }) {
  const name = architecture ? 'Luna Diagram' : 'Mermaid'
  const [light, setLight] = useState(false)
  const [source, setSource] = useState(false)
  const [diagram, setDiagram] = useState<Diagram>()
  const [error, setError] = useState('')
  const dialog = useRef<HTMLDialogElement>(null)
  const [zoom, setZoom] = useState(1)
  useEffect(() => {
    let cancelled = false
    let url: string | undefined
    setDiagram(undefined)
    setError('')
    renderDiagram(text, light, architecture).then(result => {
      if (cancelled) URL.revokeObjectURL(result.url)
      else {
        url = result.url
        setDiagram(result)
      }
    }).catch((reason: unknown) => {
      if (cancelled) return
      if (!architecture) return setError('未能绘制，请检查 Mermaid 语法、图形大小或不支持的指令。')
      const detail = reason instanceof SyntaxError ? 'JSON 语法有误'
        : reason instanceof Error ? reason.message : '请检查源码'
      setError('架构图无法绘制，' + detail + '。')
    })
    return () => {
      cancelled = true
      if (url) URL.revokeObjectURL(url)
    }
  }, [text, light, architecture])

  const save = (format: 'png' | 'svg') => {
    if (diagram) void downloadDiagram(diagram, format).catch(() => message.error('图片下载失败，请重试'))
  }
  const expand = () => {
    if (!diagram) return
    setZoom(Math.min(1, (window.innerWidth - 48) / diagram.width))
    dialog.current?.showModal()
  }

  return <section className="luna-diagram" aria-label={name + ' 图表'}>
    <div className="diagram-tools">
      <strong>{name}</strong>
      <button type="button" onClick={() => navigator.clipboard?.writeText(text)
        .then(() => message.success('已复制源码')).catch(() => message.error('请手动复制源码'))}>复制源码</button>
      {!error && <button type="button" onClick={() => setSource(!source)}>{source ? '图表' : '源码'}</button>}
      {diagram && !source && <>
        <button type="button" onClick={() => setLight(!light)}>{light ? '深色' : '浅色'}</button>
        <button type="button" onClick={expand}>放大</button>
        <button type="button" onClick={() => save('svg')}>下载 SVG</button>
        <button type="button" onClick={() => save('png')}>下载 PNG</button>
      </>}
    </div>
    {error && <div className="diagram-status">{error}</div>}
    {source || error ? <pre><code>{text}</code></pre> : diagram ?
      <button type="button" className="diagram-thumb" style={{ background: diagram.background }} onClick={expand}>
        <img alt="查看完整图表" src={diagram.url} width={diagram.width} height={diagram.height} style={{ maxWidth: diagram.width * 1.25 }}
          onError={() => setError('图片显示失败，可复制源码重试。')} />
      </button> : <div className="diagram-status">正在排版…</div>}
    <dialog ref={dialog} aria-label="图表预览" className="diagram-dialog">
      <div className="diagram-tools">
        <strong>图表预览</strong>
        <button type="button" aria-label="缩小" onClick={() => setZoom(z => Math.max(.02, z / 1.25))}>−</button>
        <button type="button" onClick={() => setZoom(1)}>{Math.round(zoom * 100)}%</button>
        <button type="button" aria-label="放大一级" onClick={() => setZoom(z => Math.min(6, z * 1.25))}>＋</button>
        <button type="button" onClick={() => save('svg')}>下载 SVG</button>
        <button type="button" onClick={() => save('png')}>下载 PNG</button>
        <button type="button" onClick={() => dialog.current?.close()}>关闭</button>
      </div>
      {diagram && <div className="diagram-scroll" style={{ background: diagram.background }}>
        <img alt="完整图表" src={diagram.url} style={{ width: diagram.width * zoom }} />
      </div>}
    </dialog>
  </section>
}

export const AssistantMessage = memo(function AssistantMessage({ content, onPreview }: {
  content: string; onPreview: (src: string) => void
}) {
  return <div className="md">
    {messageParts(content).map((part, i) => {
      if (part.kind === 'diagram' || part.kind === 'architecture') {
        return <DiagramCard key={i} text={part.text} architecture={part.kind === 'architecture'} />
      }
      if (part.kind === 'pending') return <details key={i}><summary>图表代码尚未闭合，查看源码</summary><pre>{part.text}</pre></details>
      return <div key={i} onClick={e => {
        if (e.target instanceof HTMLImageElement) {
          const src = e.target.getAttribute('src')
          if (src) onPreview(src)
        }
      }} dangerouslySetInnerHTML={{ __html: renderMarkdownHtml(part.text) }} />
    })}
  </div>
})

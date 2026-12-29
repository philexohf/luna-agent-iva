// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest'
import { architectureSvg, parseArchitecture } from './architecture'
import { messageParts } from './diagrams'

const spec = {
  title: '质检架构',
  layers: [
    { nodes: ['A', 'B', 'C', 'D'] },
    { nodes: ['规则筛查', '模型推理'], note: { title: '误判', tone: 'red' } },
    { nodes: ['归档'] },
  ],
  feedback: { from: 3, to: 2, label: '更新' },
}
const source = JSON.stringify(spec)

describe('Luna Diagram', () => {
  afterEach(() => { vi.restoreAllMocks() })

  it('waits for the closing fence and coexists with Mermaid', () => {
    const block = '```luna-diagram\n' + source
    expect(messageParts(block)[0].kind).toBe('pending')
    const parts = messageParts(block + '\n```\n\n```mermaid\nflowchart TD\n A --> B\n```')
    expect(parts.map(p => p.kind)).toEqual(['architecture', 'diagram'])
    expect(parts[0].text).toBe(source)
  })

  it.each([
    { layers: [] }, { layers: [{ nodes: [] }] }, { layers: [{ nodes: Array(5).fill('A') }] },
    { layers: [{ nodes: [{ title: 'A', tone: '__proto__' }] }] },
    { feedback: { from: 1, to: 2 } }, { feedback: { from: 4, to: 1 } },
    { feedback: { from: 2, to: 0 } }, { title: 'x'.repeat(61) },
  ])('rejects invalid layout %#', patch => {
    expect(() => parseArchitecture(JSON.stringify({ ...spec, ...patch }))).toThrow()
  })

  it('preserves long feedback in a footer while keeping short captions beside the loop', () => {
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue({
      measureText: (s: string) => ({ width: s.length * 16 }),
    } as CanvasRenderingContext2D)
    const label = '误判回流：反馈工单 → 回归集 → 复测'
    const input = JSON.stringify({ ...spec, feedback: { ...spec.feedback, label } })
    const diagram = architectureSvg(input, false)
    const short = architectureSvg(source, false)
    expect(diagram.height).toBeGreaterThan(short.height)
    expect(diagram.svg).toContain(label)
    expect(diagram.svg).toContain('>反馈</text>')
    expect(short.svg).toContain('>更新</text>')
    expect(diagram.svg).not.toContain('textLength')
  })

  it('aligns parallel modules, isolates the note and keeps text inert', () => {
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue({
      measureText: (s: string) => ({ width: s.length * 18 }),
    } as CanvasRenderingContext2D)
    const title = '<script>alert(1)</script> & 检测'
    const input = JSON.stringify({ ...spec, title })
    const render = (light: boolean) => new DOMParser().parseFromString(architectureSvg(input, light).svg, 'image/svg+xml')
    const doc = render(false)
    expect(doc.querySelector('parsererror,script')).toBeNull()
    expect(doc.querySelector('text')?.textContent).toBe(title)
    const rects = [...doc.querySelectorAll('rect[rx]')]
    expect(rects).toHaveLength(8)
    for (const attr of ['y', 'width', 'height']) {
      expect(rects[4].getAttribute(attr)).toBe(rects[5].getAttribute(attr))
    }
    expect(Number(rects[6].getAttribute('x'))).toBeGreaterThan(Number(rects[5].getAttribute('x')) + Number(rects[5].getAttribute('width')))
    expect(doc.querySelector('path[stroke-dasharray="5 5"]')?.getAttribute('d')).toContain('H42V')
    expect(render(true).querySelector('rect')?.getAttribute('fill')).not.toBe(doc.querySelector('rect')?.getAttribute('fill'))
  })
})

import { describe, expect, it } from 'vitest'
import { checkDiagram, messageParts } from './diagrams'

const flow = 'flowchart TD\n A["采集"] --> B{"合格？"}\n B -->|是| C["记录"]:::success'
const block = '```mermaid\n' + flow

describe('chat diagrams', () => {
  it('waits for the complete closing fence during streaming', () => {
    for (const end of ['', '\n`', '\n``']) {
      expect(messageParts(block + end)[0].kind).toBe('pending')
    }
    expect(messageParts(block + '\n```')).toEqual([{ kind: 'diagram', text: flow }])
  })

  it('keeps markdown around multiple diagrams', () => {
    const parts = messageParts('**开始**\n\n' + block + '\n```\n\n说明\n\n~~~Mermaid\nsequenceDiagram\n A->>B: OK\n~~~\n结束')
    expect(parts.map(p => p.kind)).toEqual(['markdown', 'diagram', 'markdown', 'diagram', 'markdown'])
    expect(parts[2].text.trim()).toBe('说明')
    expect(parts[4].text.trim()).toBe('结束')
  })

  it('preserves ordinary code and literal fenced examples', () => {
    for (const text of ['```python\nprint(1)\n```', '````md\n' + block + '\n```\n````']) {
      expect(messageParts(text)).toEqual([{ kind: 'markdown', text }])
    }
  })

  it.each([flow, 'graph LR\n data(Input) --> B', 'sequenceDiagram\n A->>B: OK', 'stateDiagram-v2\n [*] --> Ready'])('allows %s', text => {
    expect(() => checkDiagram(text)).not.toThrow()
  })

  it.each(['pie', flow + ';click A "link"', flow + '\n%%{init: {}}%%', flow + '\nstyle A fill:red',
    flow + '\nB["<img>"]', flow + 'x'.repeat(8000), flow + '\n'.repeat(140)])('rejects unsafe or unsupported input %#', text => {
    expect(() => checkDiagram(text)).toThrow()
  })
})

/** @vitest-environment jsdom */
import { describe, expect, it } from 'vitest'
import { renderMarkdownHtml } from './markdown'

describe('renderMarkdownHtml', () => {
  it('renders markdown and strips dangerous html', () => {
    const html = renderMarkdownHtml('**ok**\n\n<script>alert(1)</script><img src=x onerror=alert(1)>')
    expect(html).toContain('<strong>ok</strong>')
    expect(html.toLowerCase()).not.toContain('<script')
    expect(html.toLowerCase()).not.toContain('onerror')
  })

  it('renders fenced code blocks', () => {
    const html = renderMarkdownHtml('```python\nprint(1)\n```')
    expect(html).toContain('<pre>')
    expect(html).toContain('print(1)')
  })
})

import { describe, expect, it } from 'vitest'
import { extractMath, normalizeMathBrackets, restoreMath, unwrapBacktickMath } from './math'

describe('math delimiters', () => {
  it('normalizes standalone bracket lines to display math delimiters', () => {
    expect(normalizeMathBrackets('[\nx+1\n]')).toBe('$$\nx+1\n$$')
  })

  it('unwraps math placed inside backticks', () => {
    expect(unwrapBacktickMath('`\\(x^2\\)`')).toBe('\\(x^2\\)')
    expect(unwrapBacktickMath('`$$y+1$$`')).toBe('$$y+1$$')
  })

  it('extracts and restores inline and display math', () => {
    const md = '前 \\(x^2\\) 后\n\n$$y+1$$'
    const { text, tokens } = extractMath(md)
    expect(tokens).toHaveLength(2)
    expect(tokens[0].payload).toBe('x^2')
    expect(tokens[0].kind).toBe('math')
    if (tokens[0].kind === 'math') expect(tokens[0].display).toBe(false)
    expect(tokens[1].kind).toBe('math')
    if (tokens[1].kind === 'math') expect(tokens[1].display).toBe(true)
    expect(text).not.toContain('x^2')
    expect(restoreMath(text, tokens)).toBe(md)
  })

  it('keeps fenced code blocks untouched', () => {
    const md = '```\n\\(not math\\)\n```\n\\(x\\)'
    const { tokens } = extractMath(md)
    expect(tokens).toHaveLength(1)
    expect(tokens[0].payload).toBe('x')
  })
})

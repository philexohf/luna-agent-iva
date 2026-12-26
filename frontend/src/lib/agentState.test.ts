import { describe, expect, it } from 'vitest'
import { stateColor } from './agentState'

describe('stateColor', () => {
  it('maps task state colors', () => {
    expect(stateColor('idle')).toBe('#8b93a7')
    expect(stateColor('planning')).toBe('#ffb454')
    expect(stateColor('executing')).toBe('#2ecc71')
    expect(stateColor('pending_confirm')).toBe('#f39c12')
  })

  it('normalizes case and falls back to idle', () => {
    expect(stateColor('EXECUTING')).toBe('#2ecc71')
    expect(stateColor('unknown')).toBe('#8b93a7')
    expect(stateColor('')).toBe('#8b93a7')
  })
})

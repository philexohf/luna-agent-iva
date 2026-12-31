// @vitest-environment jsdom
import { act, type ButtonHTMLAttributes } from 'react'
import { createRoot } from 'react-dom/client'
import { expect, it, vi } from 'vitest'
import { endpoints } from '../api/endpoints'
import { SessionSearch } from './SessionSearch'

vi.mock('antd', () => ({
  Button: ({ children, onClick }: ButtonHTMLAttributes<HTMLButtonElement>) =>
    <button onClick={onClick}>{children}</button>,
}))

it('ignores late responses and previews a literal match without loading the conversation', async () => {
  vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true)
  vi.useFakeTimers()
  const el = document.createElement('div')
  const root = createRoot(el)
  const hit = {
    session_id: 'ses_1', name: '复测', updated_at: '2026-12-31', number: 4, role: 'user' as const,
    before: '<img>', match: '漏检', after: '数量', offset: 32,
  }
  let finish!: (value: { hits: typeof hit[] }) => void
  const late = new Promise<{ hits: typeof hit[] }>(resolve => { finish = resolve })
  const search = vi.spyOn(endpoints, 'searchSessions').mockReturnValueOnce(late)
    .mockResolvedValueOnce({ hits: [hit] })
  const read = vi.spyOn(endpoints, 'readSessionMessage').mockResolvedValue({
    text: '原始内容', next_offset: null, unchecked_count: 1,
    references: [{ id: 'sol_0123456789ab', version: 1, status: 'historical', detail: '当前为 v2' }],
  })
  const load = vi.spyOn(endpoints, 'loadSession')
  const onError = vi.fn()
  try {
    for (const pid of ['old', 'new']) {
      await act(async () => root.render(<SessionSearch key={pid} pid={pid} query="漏检" onError={onError} />))
      await act(async () => vi.advanceTimersByTimeAsync(300).then(() => {}))
    }
    expect(search).toHaveBeenCalledTimes(2)
    await act(async () => finish({ hits: [] }))
    expect(el.querySelector('mark')?.textContent).toBe('漏检')
    expect(el.querySelector('img')).toBeNull()
    await act(async () => el.querySelector('button')!.click())
    expect(read).toHaveBeenCalledWith('new', 'ses_1', 4, 32)
    expect(el.textContent).toContain('原始内容')
    expect(el.textContent).toContain('历史版本')
    expect(el.textContent).toContain('当前为 v2')
    expect(el.textContent).toContain('另有 1 条引用未核验')
    expect(load).not.toHaveBeenCalled()
  } finally {
    await act(async () => root.unmount())
    vi.restoreAllMocks()
    vi.useRealTimers()
    vi.unstubAllGlobals()
  }
})

// @vitest-environment jsdom
import { act, type ButtonHTMLAttributes } from 'react'
import { createRoot } from 'react-dom/client'
import { afterEach, expect, it, vi } from 'vitest'
import { endpoints } from '../api/endpoints'
import type { Job } from '../api/types'
import { JobProgress } from './JobProgress'

vi.mock('antd', () => ({
  Button: ({ loading, disabled, children, onClick }: ButtonHTMLAttributes<HTMLButtonElement> & { loading?: boolean }) =>
    <button disabled={disabled || loading} onClick={onClick}>{children}</button>,
  Progress: () => null,
  message: { success: vi.fn(), error: vi.fn(), info: vi.fn() },
}))

afterEach(() => {
  vi.restoreAllMocks()
  vi.useRealTimers()
  vi.unstubAllGlobals()
})

it('keeps the same job through a temporary failure and waits for the final result', async () => {
  vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true)
  vi.useFakeTimers()
  const job = { id: 'job_test', status: 'running', progress: 0.5 } as Job
  const poll = vi.spyOn(endpoints, 'experimentJob')
    .mockRejectedValueOnce(new TypeError('offline'))
    .mockResolvedValueOnce({ job: { ...job, finalizing: true, message: '保存' } })
    .mockResolvedValueOnce({ job: { ...job, status: 'succeeded' } })
  const finish = vi.fn()
  const error = vi.fn()
  const node = document.createElement('div')
  const root = createRoot(node)
  try {
    await act(async () => {
      root.render(<JobProgress initial={job} label="训练" onFinish={finish} onError={error} />)
    })
    await act(async () => { await vi.advanceTimersByTimeAsync(1000) })
    expect(node.textContent).toContain('正在重试')
    expect(finish).not.toHaveBeenCalled()
    await act(async () => { await vi.advanceTimersByTimeAsync(1500) })
    expect(node.querySelector('button')?.disabled).toBe(true)
    expect(node.textContent).toContain('保存')
    await act(async () => { await vi.advanceTimersByTimeAsync(1200) })
    expect(finish).toHaveBeenCalledTimes(1)
    expect(error).not.toHaveBeenCalled()
    expect(poll.mock.calls.map(([id]) => id)).toEqual([job.id, job.id, job.id])
  } finally {
    await act(async () => root.unmount())
  }
})

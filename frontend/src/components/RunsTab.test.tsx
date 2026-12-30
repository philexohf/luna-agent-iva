// @vitest-environment jsdom
import { act, type ButtonHTMLAttributes } from 'react'
import { createRoot } from 'react-dom/client'
import { afterEach, expect, it, vi } from 'vitest'
import { message } from 'antd'
import { endpoints } from '../api/endpoints'
import { ApiError } from '../api/client'
import { RunsTab } from './RunsTab'

vi.mock('antd', () => ({
  Button: ({ children, onClick }: ButtonHTMLAttributes<HTMLButtonElement>) =>
    <button onClick={onClick}>{children}</button>,
  Modal: () => null,
  Table: () => null,
  message: { error: vi.fn() },
}))

afterEach(() => {
  vi.restoreAllMocks()
  vi.useRealTimers()
  vi.unstubAllGlobals()
})

function setup() {
  vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true)
  vi.useFakeTimers()
  const jobs = vi.spyOn(endpoints, 'jobs').mockResolvedValue({ jobs: [] })
  const task = vi.spyOn(endpoints, 'projectTask').mockResolvedValue({ task: null })
  vi.spyOn(endpoints, 'runs').mockResolvedValue({ runs: [], project_id: 'p' })
  const node = document.createElement('div')
  const root = createRoot(node)
  const unauthorized = vi.fn()
  const render = (active: boolean) => act(async () => {
    root.render(<RunsTab active={active} projectId="p" refreshTick={0} onUnauthorized={unauthorized} />)
  })
  return { jobs, task, node, root, render, unauthorized }
}

it('stops polling a missing task endpoint without disrupting jobs or showing toasts', async () => {
  const { jobs, task, node, root, render } = setup()
  task.mockRejectedValueOnce(new ApiError(404, 'Not Found'))
  try {
    await render(true)
    await act(async () => { await vi.advanceTimersByTimeAsync(12000) })
    expect(task).toHaveBeenCalledTimes(1)
    expect(jobs).toHaveBeenCalledTimes(4)
    expect(node.textContent).toContain('工程任务接口不可用')
    expect(message.error).not.toHaveBeenCalled()
    await act(async () => { node.querySelector('button')!.click() })
    expect(node.textContent).toContain('暂无任务检查点')
    await render(false)
    await act(async () => { await vi.advanceTimersByTimeAsync(12000) })
    expect(task).toHaveBeenCalledTimes(2)
    expect(jobs).toHaveBeenCalledTimes(5)
    await render(true)
    expect(task).toHaveBeenCalledTimes(3)
  } finally {
    await act(async () => root.unmount())
  }
})

it('ignores late failures after tab changes and still handles active authentication errors', async () => {
  const { task, render, unauthorized, root } = setup()
  let fail!: (error: Error) => void
  task.mockImplementationOnce(() => new Promise((_, reject) => { fail = reject }))
  try {
    await render(true)
    await act(async () => { await vi.advanceTimersByTimeAsync(8000) })
    expect(task).toHaveBeenCalledTimes(1)
    await render(false)
    await act(async () => { fail(new ApiError(401, 'Unauthorized')) })
    expect(unauthorized).not.toHaveBeenCalled()
    task.mockRejectedValueOnce(new ApiError(401, 'Unauthorized'))
    await render(true)
    await act(async () => { await vi.advanceTimersByTimeAsync(8000) })
    expect(unauthorized).toHaveBeenCalledTimes(1)
    expect(task).toHaveBeenCalledTimes(2)
  } finally {
    await act(async () => root.unmount())
  }
})

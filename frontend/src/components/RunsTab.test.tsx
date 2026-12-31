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
  Tag: "span",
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


it('filters project jobs, verifies linked completions once and supports explicit rechecks', async () => {
  const { jobs, task, render, root, node } = setup()
  const job = {
    id: 'j', owner: 'u', status: 'succeeded', kind: 'experiment', progress: 1,
    metadata: { project_id: 'p' }, result: {}, message: '', error: null,
    created_at: '', started_at: null, finished_at: null,
  }
  jobs.mockResolvedValue({ jobs: [job, { ...job, id: 'unlinked' }] })
  const snapshot = { id: 't', state: 'paused', job_states: { j: 'succeeded' } }
  task.mockResolvedValue({ task: snapshot })
  const verify = vi.spyOn(endpoints, 'verifyProjectTask').mockResolvedValue({
    task: { ...snapshot, job_evidence: { j: { verified: true } } },
  })
  try {
    await render(true)
    expect(jobs).toHaveBeenCalledWith(30, 'p')
    expect(verify).toHaveBeenCalledWith('p', 't')
    expect(node.textContent).toContain('证据已核验')
    expect(node.textContent).toContain('未关联当前工程任务')
    await act(async () => { await vi.advanceTimersByTimeAsync(12000) })
    expect(verify).toHaveBeenCalledTimes(1)
    verify.mockResolvedValue({ task: { ...snapshot, job_evidence: { j: { verified: false } } } })
    await act(async () => { node.querySelector('button')!.click() })
    expect(verify).toHaveBeenCalledTimes(2)
    expect(node.textContent).toContain('证据失效或无法核验')
  } finally {
    await act(async () => root.unmount())
  }
})


it('shows checkpoint guidance and keeps cumulative rounds separate from the segment limit', async () => {
  const { task, root, node, render } = setup()
  task.mockResolvedValue({ task: {
    id: 't', state: 'paused', pause_reason: 'job', status_code: 'waiting_job',
    status_label: '等待后台作业', next_action: '完成后用 /task-status 核验证据。',
    rounds: 9, segment_rounds: 1, limit: 2, job_states: { j: 'running' },
  } })
  try {
    await render(true)
    expect(node.textContent).toContain('等待后台作业')
    expect(node.textContent).toContain('/task-status')
    expect(node.textContent).toContain('累计轮次9')
    expect(node.textContent).toContain('本段轮次1 / 2')
    expect(node.textContent).not.toContain('暂停：job')
  } finally {
    await act(async () => root.unmount())
  }
})

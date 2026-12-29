// @vitest-environment jsdom
import { act } from 'react'
import { createRoot } from 'react-dom/client'
import { expect, it, vi } from 'vitest'
import { endpoints } from '../api/endpoints'
import { DeploymentTab } from './DeploymentTab'

vi.mock('antd', () => ({
  Button: () => null,
  Input: Object.assign(() => null, { TextArea: () => null }),
  Modal: () => null,
  Tag: 'span',
  message: { error: vi.fn() },
}))

it.each(['verification_failed', 'verified', 'accepted'])('shows only current acceptance for %s', async status => {
  vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true)
  vi.spyOn(endpoints, 'solutions').mockResolvedValue({ project_id: 'p', solutions: [] })
  vi.spyOn(endpoints, 'deployments').mockResolvedValue({
    project_id: 'p',
    deployments: [{
      deployment_id: 'dep', status, verification: { ok: status !== 'verification_failed' },
      acceptance: { status: 'passed' }, // Older records may retain a stale acceptance.
    }],
  })
  const node = document.createElement('div')
  const root = createRoot(node)
  try {
    await act(async () => root.render(
      <DeploymentTab projectId="p" refreshTick={0} onRefresh={vi.fn()} onUnauthorized={vi.fn()} />,
    ))
    expect(node.textContent).toContain(status)
    expect(node.textContent?.includes('验收 passed')).toBe(status === 'accepted')
    expect(node.textContent?.includes('待验收')).toBe(status === 'verified')
  } finally {
    act(() => root.unmount())
    vi.restoreAllMocks()
    vi.unstubAllGlobals()
  }
})

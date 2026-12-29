// @vitest-environment jsdom
import { act } from 'react'
import { createRoot } from 'react-dom/client'
import { expect, it, vi } from 'vitest'
import { endpoints } from '../api/endpoints'
import type { BatchProfile, RunRecord } from '../api/types'
import { BatchQuality } from './BatchQuality'

vi.mock('antd', () => ({
  Button: ({ children, onClick }: { children: string; onClick: () => void }) =>
    <button onClick={onClick}>{children}</button>,
}))

it('filters baselines and clears the previous result when selection changes', async () => {
  vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true)
  const run = (id: string, project_id = 'p', status = 'succeeded') =>
    ({ id, project_id, status, started_at: '2026-01-01', results: [] } as unknown as RunRecord)
  const current = run('now')
  const profile: BatchProfile = {
    run_id: 'now', total: 4, unique: 4, duplicates: 0, labeled_ok: 4, labeled_ng: 0, coverage: 1,
    predicted_ng_rate: .25, fp: 1, fn: null, fpr: .25, fnr: null, sampled: 4,
    median_gray: 100, dark_fraction: .01, bright_fraction: 0, highlight_rate: 0, focus_count: 0, median_focus: null,
  }
  const request = vi.spyOn(endpoints, 'batchQuality').mockResolvedValue({
    current: profile, baseline: { ...profile, run_id: 'old', fp: 0, fpr: 0 },
    comparison: { gray_tv: .5, shared: 0, same_model_and_params: true, delta: { fpr: .25 } },
    warnings: ['缺少 NG 标注'],
    strategy: [
      { code: 'labels', title: '补齐回归标注', evidence: '缺少一个类别', verify: '人工核对' },
      { code: 'review', title: '对照样本', evidence: '存在误判', verify: '只复核原图' },
    ],
  })
  const node = document.createElement('div')
  const root = createRoot(node)
  try {
    await act(async () => root.render(<BatchQuality current={current} onError={vi.fn()}
      runs={[current, run('old'), run('other', 'q'), run('failed', 'p', 'failed')]} />))
    const select = node.querySelector('select')!
    expect(Array.from(select.options, o => o.value)).toEqual(['', 'old'])
    const choose = (value: string) => act(() => {
      select.value = value
      select.dispatchEvent(new Event('change', { bubbles: true }))
    })
    choose('old')
    await act(async () => node.querySelector('button')!.click())
    expect(request).toHaveBeenCalledWith('now', 'old')
    expect(node.textContent).toContain('+25.00 个百分点')
    expect(node.textContent).toContain('缺少 NG 标注')
    expect(node.textContent).toContain('优先建议 · 补齐回归标注')
    expect(node.querySelector('details')?.textContent).toContain('只复核原图')
    choose('')
    expect(node.querySelector('table')).toBeNull()
    expect(node.textContent).not.toContain('优先建议')
  } finally {
    act(() => root.unmount())
    vi.restoreAllMocks()
    vi.unstubAllGlobals()
  }
})

// @vitest-environment jsdom
import { afterEach, expect, it, vi } from 'vitest'
import { endpoints } from './endpoints'
import { loadInspection } from './inspection'

afterEach(() => vi.unstubAllGlobals())

it('binds adaptive approval to the selected evidence and candidate budget', async () => {
  const request = vi.fn(async (_url: string, _init: RequestInit) => new Response('{}'))
  vi.stubGlobal('fetch', request)
  await endpoints.startAdaptive('sol', 2, 'ctx', 'ev', 4)
  expect(JSON.parse(String(request.mock.calls[0][1].body))).toEqual({
    confirm: true, version: 2, context_id: 'ctx', evidence_id: 'ev', adaptive_budget: 4,
  })
})

it('requests an optional, explicitly selected batch baseline', async () => {
  const request = vi.fn(async (_url: string) => new Response('{}'))
  vi.stubGlobal('fetch', request)
  await endpoints.batchQuality('current')
  await endpoints.batchQuality('current', 'a&b')
  expect(request.mock.calls.map(([path]) => path)).toEqual([
    '/api/runs/current/batch-quality',
    '/api/runs/current/batch-quality?baseline_id=a%26b',
  ])
})

it('pins the selected solution version and separates trial approval from adoption', async () => {
  const request = vi.fn(async (_url: string, _init: RequestInit) => new Response('{}'))
  vi.stubGlobal('fetch', request)
  await endpoints.startExperiment('sol_1', 3, [{ min_area: 8 }], 'snapshot')
  expect(request.mock.calls[0][0]).toBe('/api/solutions/sol_1/experiments')
  expect(JSON.parse(String(request.mock.calls[0][1].body))).toEqual({
    confirm: true, version: 3, candidates: [{ min_area: 8 }], context_id: 'snapshot',
  })
  expect(request).toHaveBeenCalledTimes(1)
  await endpoints.adoptExperiment('sol_1', 'exp_1')
  expect(request.mock.calls[1][0]).toBe('/api/solutions/sol_1/experiments/exp_1/adopt')
  expect(JSON.parse(String(request.mock.calls[1][1].body))).toEqual({ confirm: true })
})

it('surfaces stale evidence errors without retrying adoption', async () => {
  const request = vi.fn(async () => new Response('{"detail":"实验已失效"}', { status: 409 }))
  vi.stubGlobal('fetch', request)
  await expect(endpoints.adoptExperiment('sol_1', 'exp_1')).rejects.toThrow('实验已失效')
  expect(request).toHaveBeenCalledTimes(1)
})

it('checks both snapshots and loads one original using the baseline index', async () => {
  const file = 'a/b & c.png'
  const request = vi.fn()
    .mockResolvedValueOnce(Response.json({ file, sha256: 'same', index: 2 }))
    .mockResolvedValueOnce(Response.json({ file, sha256: 'same', index: 7 }))
    .mockResolvedValueOnce(new Response('image'))
  vi.stubGlobal('fetch', request)
  const data = await loadInspection({ run: 'a', candidate: 'b', file }, new AbortController().signal)
  expect(data.results).toHaveLength(2)
  expect(request.mock.calls.map(call => call[0])).toEqual([
    '/api/runs/a/inspection?file=a%2Fb%20%26%20c.png',
    '/api/runs/b/inspection?file=a%2Fb%20%26%20c.png',
    '/api/runs/a/samples/2',
  ])
})

it('rejects different images before fetching any pixels', async () => {
  const file = 'sample.png'
  const request = vi.fn()
    .mockResolvedValueOnce(Response.json({ file, sha256: 'old' }))
    .mockResolvedValueOnce(Response.json({ file, sha256: 'new' }))
  vi.stubGlobal('fetch', request)
  await expect(loadInspection({ file, run: 'a', candidate: 'b' }, new AbortController().signal))
    .rejects.toThrow('运行样本不一致')
  expect(request).toHaveBeenCalledTimes(2)
})

it('requests exactly one version for a standalone regression check', async () => {
  const request = vi.fn(async (_url: string, _init: RequestInit) => new Response('{}'))
  vi.stubGlobal('fetch', request)
  await endpoints.startExperiment('sol_1', 2, undefined, 'snapshot2', true)
  expect(JSON.parse(String(request.mock.calls[0][1].body))).toEqual({
    confirm: true, version: 2, context_id: 'snapshot2', baseline_only: true,
  })
})

it('separates saving evidence from running an approved historical comparison', async () => {
  const request = vi.fn(async (_url: string, _init: RequestInit) => new Response('{}'))
  vi.stubGlobal('fetch', request)
  await endpoints.saveExperience('source', 'note')
  expect(request.mock.calls[0][0]).toBe('/api/solutions/source/experiences')
  expect(JSON.parse(String(request.mock.calls[0][1].body))).toEqual({ confirm: true, experience_id: 'note' })
  await endpoints.startExperiment('target', 1, undefined, 'current', false, 'note')
  expect(JSON.parse(String(request.mock.calls[1][1].body))).toEqual({
    confirm: true, version: 1, context_id: 'current', baseline_only: false, experience_id: 'note',
  })
})

it('pins joint review to the displayed evidence and opts into model use separately', async () => {
  const request = vi.fn(async (_url: string, _init: RequestInit) => new Response('{}'))
  vi.stubGlobal('fetch', request)
  await endpoints.startJointReview('sol', 'proof')
  await endpoints.startJointReview('sol', 'proof', true)
  await endpoints.startJointReview('sol', 'proof', true, true)
  expect(request.mock.calls[0][0]).toBe('/api/solutions/sol/joint-review')
  expect(request.mock.calls.map(call => JSON.parse(String(call[1].body)))).toEqual([
    { confirm: true, evidence_id: 'proof', use_model: false },
    { confirm: true, evidence_id: 'proof', use_model: true },
    { confirm: true, evidence_id: 'proof', use_model: true, cross_review: true },
  ])
})

it('submits only the pinned route and explicit primary approval, never the summary', async () => {
  const request = vi.fn(async (_url: string, _init: RequestInit) => new Response('{}'))
  vi.stubGlobal('fetch', request)
  await endpoints.startRoutedReview('sol', 'proof', 'route', true)
  expect(JSON.parse(String(request.mock.calls[0][1].body))).toEqual({
    confirm: true, evidence_id: 'proof', route_id: 'route', approve_primary: true,
  })
})

it('sends both approved regression limits with the evidence and cap', async () => {
  const request = vi.fn(async (_url: string, _init: RequestInit) => new Response('{}'))
  vi.stubGlobal('fetch', request)
  const goal = { max_fn: 0, max_fp: 2 }
  await endpoints.startAdaptive('sol', 2, 'ctx', 'ev', 3, goal)
  expect(JSON.parse(String(request.mock.calls[0][1].body))).toEqual({
    confirm: true, version: 2, context_id: 'ctx', evidence_id: 'ev', adaptive_budget: 3, goal,
  })
})

it('pins edits and rollback to the displayed versions, including legacy ticket revision zero', async () => {
  const request = vi.fn(async (_url: string, _init: RequestInit) => new Response('{}'))
  vi.stubGlobal('fetch', request)
  await endpoints.applySolution('sol', { score: 1 }, 'review', 4)
  await endpoints.rollbackSolution('sol', 1, 4)
  await endpoints.updateFeedbackStatus('fb', 'verified', 0)
  expect(request.mock.calls.map(([, init]) => JSON.parse(String(init.body)))).toEqual([
    { patch: { score: 1 }, reason: 'review', expected_version: 4 },
    { version: 1, reason: '手动回滚', expected_version: 4 },
    { status: 'verified', expected_revision: 0 },
  ])
})

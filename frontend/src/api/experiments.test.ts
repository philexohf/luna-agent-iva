// @vitest-environment jsdom
import { afterEach, expect, it, vi } from 'vitest'
import { endpoints } from './endpoints'

afterEach(() => vi.unstubAllGlobals())

it('pins the selected solution version and separates trial approval from adoption', async () => {
  const request = vi.fn(async (_url: string, _init: RequestInit) => new Response('{}'))
  vi.stubGlobal('fetch', request)
  await endpoints.startExperiment('sol_1', 3, [{ min_area: 8 }])
  expect(request.mock.calls[0][0]).toBe('/api/solutions/sol_1/experiments')
  expect(JSON.parse(String(request.mock.calls[0][1].body))).toEqual({
    confirm: true, version: 3, candidates: [{ min_area: 8 }],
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

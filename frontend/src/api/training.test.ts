// @vitest-environment jsdom
import { afterEach, expect, it, vi } from 'vitest'
import { endpoints } from './endpoints'

afterEach(() => vi.unstubAllGlobals())

it('sends explicit backend and epochs to the training job', async () => {
  const request = vi.fn(async (_path: string, _init: RequestInit) => new Response('{}'))
  vi.stubGlobal('fetch', request)
  await endpoints.trainDataset('p', 'ds', 'segment', 12)
  expect(JSON.parse(String(request.mock.calls[0][1].body))).toEqual({
    confirm: true, dataset_id: 'ds', backend: 'segment', epochs: 12,
  })
})

it('scopes training requests to the project and keeps registration separate', async () => {
  const request = vi.fn(async (_path: string, _init: RequestInit) => new Response('{}'))
  vi.stubGlobal('fetch', request)
  await endpoints.training('p')
  await endpoints.importDataset('p', 'samples.json')
  await endpoints.trainDataset('p', 'dataset_1')
  expect(request).toHaveBeenCalledTimes(3)
  await endpoints.registerTraining('p', 'training_1')
  const url = '/api/projects/p/training'
  expect(request.mock.calls.map(([path]) => path)).toEqual([url, url + '/import', url + '/start', url + '/register'])
  expect(request.mock.calls.slice(1).map(([, init]) => JSON.parse(String(init.body)))).toEqual([
    { confirm: true, manifest: 'samples.json' },
    { confirm: true, dataset_id: 'dataset_1' },
    { confirm: true, training_id: 'training_1' },
  ])
})

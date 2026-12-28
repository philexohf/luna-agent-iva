// @vitest-environment jsdom
import { afterEach, expect, it, vi } from 'vitest'
import { streamChat } from './endpoints'
import { useChatStore } from '../store/chat'

afterEach(() => {
  vi.unstubAllGlobals()
  useChatStore.getState().reset()
})

it.each(['project-a', null])('pins the chat to the displayed project %s', async (projectId) => {
  const request = vi.fn(async (_url: string, _init: RequestInit) =>
    new Response('event: done\ndata: {"ok":true}\n\n'))
  vi.stubGlobal('fetch', request)
  await streamChat('review', { onEvent: vi.fn(), signal: new AbortController().signal }, undefined, ['ref'], projectId)
  expect(JSON.parse(String(request.mock.calls[0][1].body))).toEqual({
    project_id: projectId, message: 'review', attachments: ['ref'],
  })
})

it('retains partial text but reports a lost stream without a terminal event', async () => {
  vi.stubGlobal('fetch', async () => new Response('event: text\ndata: "partial"\n\n'))
  const onEvent = vi.fn()
  await expect(streamChat('review', { onEvent, signal: new AbortController().signal })).rejects.toThrow('连接中断')
  expect(onEvent).toHaveBeenCalledWith('text', 'partial')
})

it('marks only outstanding tools as interrupted when the turn stops', () => {
  const store = useChatStore.getState()
  store.setBusy(true)
  store.toolStart('1', 'first', '')
  store.toolDone('1', 'first', 'success')
  store.toolStart('2', 'second', '')
  store.setBusy(false)
  expect(useChatStore.getState().entries).toMatchObject([
    { id: '1', status: 'success' }, { id: '2', status: 'interrupted' },
  ])
})

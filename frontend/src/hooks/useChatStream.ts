import { useCallback, useEffect, useRef, useState } from 'react'
import { endpoints, streamChat } from '../api/endpoints'
import { useChatStore } from '../store/chat'

let activeReset: (() => void) | null = null

export function resetActiveChat() {
  activeReset?.()
}

export interface PendingConfirm {
  id: string
  name: string
  detail: string
}

export interface PendingAsk {
  id: string
  question: string
  options: string[]
  multi: boolean
  allow_skip: boolean
}

export function useChatStream(options?: {
  projectId?: string | null
  onRefresh?: () => void
  onUnauthorized?: () => void
}) {
  const [pendingConfirm, setPendingConfirm] = useState<PendingConfirm | null>(null)
  const [pendingAsk, setPendingAsk] = useState<PendingAsk | null>(null)
  const abortRef = useRef<AbortController | null>(null)

  const handleEvent = useCallback((event: string, payload: unknown) => {
    const store = useChatStore.getState()
    if (event === 'text') {
      const chunk = typeof payload === 'string' ? payload : String((payload as { content?: string })?.content || '')
      if (chunk) store.appendText(chunk)
    } else if (event === 'reason') {
      const chunk = typeof payload === 'string' ? payload : String((payload as { content?: string })?.content || '')
      if (chunk) store.appendReasoning(chunk)
    } else if (event === 'tool_start') {
      const p = payload as { id?: string; name?: string; args?: string }
      store.toolStart(p.id || p.name || 'tool', p.name || '工具', p.args || '')
    } else if (event === 'tool') {
      const p = payload as { id?: string; name?: string; status?: string }
      const st = p.status === 'success' ? 'success' : p.status === 'interrupted' ? 'interrupted' : p.status === 'failed' ? 'failed' : p.status === 'error' ? 'failed' : 'success'
      store.toolDone(p.id || p.name || 'tool', p.name || '工具', st)
    } else if (event === 'confirm') {
      const p = payload as { id: string; name?: string; detail?: string }
      if (p?.id) setPendingConfirm({ id: p.id, name: p.name || '审批', detail: p.detail || '' })
    } else if (event === 'ask') {
      const p = payload as { id: string; question?: string; options?: string[]; multi?: boolean; allow_skip?: boolean }
      if (p?.id) {
        setPendingAsk({
          id: p.id,
          question: p.question || '',
          options: p.options || [],
          multi: !!p.multi,
          allow_skip: p.allow_skip !== false,
        })
      }
    } else if (event === 'todo') {
      const items = Array.isArray(payload) ? payload : (payload as { items?: unknown[] })?.items
      if (Array.isArray(items)) store.setTodos(items as never[])
    } else if (event === 'image') {
      const p = payload as { urls?: string[] }
      const md = (p.urls || []).map((u) => `![图片](${u})`).join('\n')
      if (md) store.appendText(`\n${md}\n`)
    } else if (event === 'error') {
      const msg = typeof payload === 'string' ? payload : String((payload as { message?: string })?.message || '执行出错')
      store.addNote(msg, 'error')
    } else if (event === 'done') {
      // 结束
    }
  }, [])

  const send = useCallback(
    async (text: string, images?: string[], attachments?: string[]) => {
      const store = useChatStore.getState()
      if (store.busy) {
        store.addNote('当前对话尚未结束，请稍候发送或先停止', 'info')
        return
      }
      const attachmentMeta = (attachments || []).map((file_id) => ({ file_id }))
      store.addUser(text, images, attachmentMeta)
      store.addAssistant()
      store.setBusy(true)
      const controller = new AbortController()
      abortRef.current = controller
      let refresh = false
      try {
        await streamChat(text, {
          signal: controller.signal,
          onEvent(event, payload) {
            if (abortRef.current !== controller || controller.signal.aborted) return
            if (event === 'tool' || (event === 'done' && payload && typeof payload === 'object'
                && 'project_id' in payload && payload.project_id !== options?.projectId)) {
              refresh = true
            }
            handleEvent(event, payload)
          },
        }, images, attachments, options?.projectId)
      } catch (e) {
        if (abortRef.current !== controller) return
        const err = e as Error & { status?: number }
        if (err.name === 'AbortError') {
          if (useChatStore.getState().busy) store.addNote('已停止手动对话', 'info')
        } else if (err.status === 401) {
          store.addNote('未认证或 token 已失效，请重新登录', 'error')
          options?.onUnauthorized?.()
        } else {
          store.addNote(err.message || '对话失败', 'error')
          if (err.status === 409) refresh = true
        }
      } finally {
        if (abortRef.current === controller) {
          setPendingConfirm(null)
          setPendingAsk(null)
          store.setBusy(false)
          abortRef.current = null
          if (refresh) options?.onRefresh?.()
        }
      }
    },
    [handleEvent, options],
  )

  const stop = useCallback(() => {
    abortRef.current?.abort()
    setPendingConfirm(null)
    setPendingAsk(null)
  }, [])

  const resetChat = useCallback(() => {
    abortRef.current?.abort()
    abortRef.current = null
    setPendingConfirm(null)
    setPendingAsk(null)
    useChatStore.getState().reset()
  }, [])

  useEffect(() => {
    activeReset = resetChat
    return () => {
      if (activeReset === resetChat) activeReset = null
    }
  }, [resetChat])

  const resolveConfirm = useCallback(
    async (approved: boolean) => {
      if (!pendingConfirm) return
      const id = pendingConfirm.id
      setPendingConfirm(null)
      try {
        await endpoints.confirm(id, approved)
      } catch (e) {
        useChatStore.getState().addNote((e as Error).message, 'error')
      }
    },
    [pendingConfirm],
  )

  const resolveAsk = useCallback(
    async (answer: string | null, skipped = false) => {
      if (!pendingAsk) return
      const id = pendingAsk.id
      setPendingAsk(null)
      try {
        await endpoints.answer(id, answer, skipped)
      } catch (e) {
        useChatStore.getState().addNote((e as Error).message, 'error')
      }
    },
    [pendingAsk],
  )

  return { send, stop, pendingConfirm, resolveConfirm, pendingAsk, resolveAsk }
}

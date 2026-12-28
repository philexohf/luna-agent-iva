import { create } from 'zustand'

export interface UiMessage {
  role: 'user' | 'assistant'
  content: string
  reasoning?: string
}

export type ToolStatus = 'pending' | 'success' | 'failed' | 'interrupted'

export interface ChatAttachment {
  file_id: string
  name?: string
  /** 图片附件的展示地址（/api/.../raw）；仅本地预览用，不发给服务端 */
  preview?: string
}

export interface ChatDraftHandle {
  /** 附件面板「引用到对话」：把附件加入聊天输入栏，返回是否已加入 */
  addAttachment: (attachment: ChatAttachment) => boolean
}

export type ChatEntry =
  | {
      kind: 'message'
      id: string
      role: 'user' | 'assistant'
      content: string
      reasoning?: string
      images?: string[]
      attachments?: ChatAttachment[]
    }
  | { kind: 'tool'; id: string; name: string; args: string; status: ToolStatus }
  | { kind: 'note'; id: string; text: string; level: 'info' | 'error' }

export interface TodoItem {
  id?: string
  content?: string
  title?: string
  status: 'pending' | 'doing' | 'done' | 'skipped'
}

interface ChatState {
  entries: ChatEntry[]
  todos: TodoItem[]
  busy: boolean
  setTodos: (todos: TodoItem[]) => void
  addUser: (text: string, images?: string[], attachments?: ChatAttachment[]) => void
  addAssistant: () => void
  appendText: (chunk: string) => void
  appendReasoning: (chunk: string) => void
  toolStart: (id: string, name: string, args: string) => void
  toolDone: (id: string, name: string, status: ToolStatus) => void
  addNote: (text: string, level?: 'info' | 'error') => void
  removeNote: (id: string) => void
  setBusy: (busy: boolean) => void
  reset: () => void
  loadMessages: (messages: Array<{ role: string; content: unknown }>) => void
}

let seq = 0

function nextId(prefix: string): string {
  seq += 1
  return `${prefix}_${Date.now()}_${seq}`
}

function contentParts(content: unknown): { text: string; images: string[] } {
  if (typeof content === 'string') return { text: content, images: [] }
  if (!Array.isArray(content)) return { text: '', images: [] }
  const texts: string[] = []
  const images: string[] = []
  for (const item of content) {
    if (!item || typeof item !== 'object') continue
    const part = item as { type?: string; text?: string; image_url?: { url?: string } | string }
    if (typeof part.text === 'string') {
      if (part.text) texts.push(part.text)
      continue
    }
    if (part.type === 'image_url' || part.type === 'input_image' || part.type === 'image') {
      const url = typeof part.image_url === 'string' ? part.image_url : part.image_url?.url
      if (url) images.push(url)
    }
  }
  return { text: texts.join('\n'), images }
}

export const useChatStore = create<ChatState>((set) => ({
  entries: [],
  todos: [],
  busy: false,
  setTodos: (todos) => set({ todos }),
  addUser: (text, images, attachments) =>
    set((s) => {
      const previews = (attachments || []).map((a) => a.preview).filter((url): url is string => !!url)
      const displayImages = [...(images || []), ...previews]
      const meta = (attachments || []).map(({ file_id, name }) => ({ file_id, name }))
      return {
        entries: [
          ...s.entries,
          {
            kind: 'message',
            id: nextId('u'),
            role: 'user',
            content: text,
            images: displayImages.length ? displayImages : undefined,
            attachments: meta.length ? meta : undefined,
          },
        ],
      }
    }),
  addAssistant: () =>
    set((s) => ({ entries: [...s.entries, { kind: 'message', id: nextId('a'), role: 'assistant', content: '' }] })),
  appendText: (chunk) =>
    set((s) => {
      const entries = [...s.entries]
      const last = entries[entries.length - 1]
      if (last && last.kind === 'message' && last.role === 'assistant') {
        entries[entries.length - 1] = { ...last, content: last.content + chunk }
      } else {
        entries.push({ kind: 'message', id: nextId('a'), role: 'assistant', content: chunk })
      }
      return { entries }
    }),
  appendReasoning: (chunk) =>
    set((s) => {
      const entries = [...s.entries]
      const last = entries[entries.length - 1]
      if (last && last.kind === 'message' && last.role === 'assistant') {
        entries[entries.length - 1] = { ...last, reasoning: (last.reasoning || '') + chunk }
      } else {
        entries.push({ kind: 'message', id: nextId('a'), role: 'assistant', content: '', reasoning: chunk })
      }
      return { entries }
    }),
  toolStart: (id, name, args) =>
    set((s) => {
      const existing = s.entries.findIndex((e) => e.kind === 'tool' && e.id === id)
      if (existing >= 0) {
        const entries = [...s.entries]
        entries[existing] = { kind: 'tool', id, name, args, status: 'pending' }
        return { entries }
      }
      return { entries: [...s.entries, { kind: 'tool', id, name, args, status: 'pending' }] }
    }),
  toolDone: (id, name, status) =>
    set((s) => {
      const existing = s.entries.findIndex((e) => e.kind === 'tool' && e.id === id)
      const entries = [...s.entries]
      if (existing >= 0) {
        const prev = entries[existing]
        entries[existing] = {
          kind: 'tool',
          id,
          name: (prev as { name?: string }).name || name,
          args: (prev as { args?: string }).args || '',
          status,
        }
      } else {
        entries.push({ kind: 'tool', id, name, args: '', status })
      }
      return { entries }
    }),
  addNote: (text, level = 'info') => {
    const id = nextId('n')
    set((s) => ({ entries: [...s.entries, { kind: 'note', id, text, level }] }))
    if (level === 'info') {
      setTimeout(() => {
        useChatStore.getState().removeNote(id)
      }, 5000)
    }
  },
  removeNote: (id) => set((s) => ({ entries: s.entries.filter((e) => !(e.kind === 'note' && e.id === id)) })),
  setBusy: (busy) => set((s) => ({
    busy,
    entries: busy ? s.entries : s.entries.map((entry) =>
      entry.kind === 'tool' && entry.status === 'pending' ? { ...entry, status: 'interrupted' as const } : entry),
  })),
  reset: () => set({ entries: [], todos: [], busy: false }),
  loadMessages: (messages) =>
    set({
      entries: messages
        .filter((m) => m.role === 'user' || m.role === 'assistant')
        .map((m) => ({ m, ...contentParts(m.content) }))
        .filter(({ text, images }) => text.trim().length > 0 || images.length > 0)
        .map(({ m, text, images }) => ({
          kind: 'message' as const,
          id: nextId(m.role === 'user' ? 'u' : 'a'),
          role: m.role as 'user' | 'assistant',
          content: text,
          images: images.length ? images : undefined,
        })),
    }),
}))

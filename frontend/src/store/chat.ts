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

function contentToText(content: unknown): string {
  if (typeof content === 'string') return content
  return ''
}

export const useChatStore = create<ChatState>((set) => ({
  entries: [],
  todos: [],
  busy: false,
  setTodos: (todos) => set({ todos }),
  addUser: (text, images, attachments) =>
    set((s) => ({
      entries: [
        ...s.entries,
        {
          kind: 'message',
          id: nextId('u'),
          role: 'user',
          content: text,
          images: images && images.length ? images : undefined,
          attachments: attachments && attachments.length ? attachments : undefined,
        },
      ],
    })),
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
        .filter((m) => (m.role === 'user' || m.role === 'assistant') && contentToText(m.content).trim())
        .map((m) => ({
          kind: 'message' as const,
          id: nextId(m.role === 'user' ? 'u' : 'a'),
          role: m.role as 'user' | 'assistant',
          content: contentToText(m.content),
        })),
    }),
}))

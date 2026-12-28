import { beforeEach, describe, expect, it } from 'vitest'
import { useChatStore } from './chat'

beforeEach(() => {
  useChatStore.setState({ entries: [], todos: [], busy: false })
})

describe('chat store', () => {
  it('loads image messages stored as content parts', () => {
    useChatStore.getState().loadMessages([
      { role: 'system', content: 'ignored' },
      {
        role: 'user',
        content: [
          { type: 'text', text: '看下附件中的图像\n\n[图片附件 a.png]' },
          { type: 'image_url', image_url: { url: '/api/projects/p/uploads/0123456789ab/raw' } },
        ],
      },
      { role: 'assistant', content: '我看到了缺陷' },
      { role: 'user', content: [{ type: 'image_url', image_url: { url: '/x.png' } }] },
      { role: 'user', content: '' },
    ])
    const entries = useChatStore.getState().entries
    expect(entries).toHaveLength(3)
    expect(entries[0]).toMatchObject({
      role: 'user',
      content: '看下附件中的图像\n\n[图片附件 a.png]',
      images: ['/api/projects/p/uploads/0123456789ab/raw'],
    })
    expect(entries[1]).toMatchObject({ role: 'assistant', content: '我看到了缺陷' })
    expect(entries[2]).toMatchObject({ role: 'user', content: '', images: ['/x.png'] })
  })

  it('turns attachment previews into user message images and strips them from meta', () => {
    useChatStore.getState().addUser('看图', undefined, [
      { file_id: '0123456789ab', name: '缺陷.png', preview: '/api/projects/p/uploads/0123456789ab/raw' },
      { file_id: 'abcdef012345', name: '标准.md' },
    ])
    const entry = useChatStore.getState().entries[0]
    expect(entry).toMatchObject({
      role: 'user',
      images: ['/api/projects/p/uploads/0123456789ab/raw'],
      attachments: [
        { file_id: '0123456789ab', name: '缺陷.png' },
        { file_id: 'abcdef012345', name: '标准.md' },
      ],
    })
    if (entry.kind !== 'message') throw new Error('expected message entry')
    expect('preview' in (entry.attachments?.[0] || {})).toBe(false)
  })
})

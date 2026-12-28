import { useImperativeHandle, type Ref, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { Button, Input, Modal, Tag, message } from 'antd'
import { PaperClipOutlined } from '@ant-design/icons'
import { useChatStore, type ChatAttachment, type ChatDraftHandle } from '../store/chat'
import { useChatStream } from '../hooks/useChatStream'
import { renderMarkdownHtml } from '../lib/markdown'
import { endpoints, uploadAttachment } from '../api/endpoints'
import type { ReviewComposer } from '../lib/reviewDraft'
import { VoiceInput } from './VoiceInput'

function parseDetail(detail: string): {
  risk?: Record<string, unknown>
  args?: Record<string, unknown>
  sessionApproval?: boolean
} {
  try {
    const data = JSON.parse(detail)
    if (data && typeof data === 'object') {
      const risk = data._risk && typeof data._risk === 'object' ? (data._risk as Record<string, unknown>) : undefined
      const args = { ...data }
      const sessionApproval = Boolean(args._session_approval)
      delete args._risk
      delete args._session_approval
      return { risk, args, sessionApproval }
    }
  } catch {
    /* plain text */
  }
  return {}
}

const IMAGE_EXTS = new Set(['.png', '.jpg', '.jpeg', '.webp', '.gif'])

interface ChatPanelProps {
  reviewComposer?: Ref<ReviewComposer>
  draftRef?: Ref<ChatDraftHandle>
  projectId?: string | null
  model?: string
  multimodal?: boolean
  phase?: string
  onPhaseChange?: (phase: 'plan' | 'execute') => void
  onModelChanged?: () => void
  onOpenSettings?: () => void
  onOpenSessions?: () => void
  onClearHistory?: () => void
  onRefresh?: () => void
  onUnauthorized: () => void
}

type LlmSettings = Awaited<ReturnType<typeof endpoints.settings>>

export function ChatPanel({
  reviewComposer,
  draftRef,
  projectId,
  model,
  multimodal,
  phase,
  onPhaseChange,
  onModelChanged,
  onOpenSettings,
  onOpenSessions,
  onClearHistory,
  onRefresh,
  onUnauthorized,
}: ChatPanelProps) {
  const entries = useChatStore((s) => s.entries)
  const todos = useChatStore((s) => s.todos)
  const busy = useChatStore((s) => s.busy)
  const [text, setText] = useState('')
  const [attachments, setAttachments] = useState<ChatAttachment[]>([])
  const [uploadingAttach, setUploadingAttach] = useState(false)
  const [previewImage, setPreviewImage] = useState<string | null>(null)
  const [askAnswer, setAskAnswer] = useState('')
  const [modelMenuOpen, setModelMenuOpen] = useState(false)
  const [llmSettings, setLlmSettings] = useState<LlmSettings | null>(null)
  const imageRef = useRef<HTMLInputElement | null>(null)
  const fileRef = useRef<HTMLInputElement | null>(null)
  const chatRef = useRef<HTMLDivElement>(null)
  const contentRef = useRef<HTMLDivElement>(null)
  const followLatest = useRef(true)

  // History replacement can leave the new conversation at the same height.
  useLayoutEffect(() => {
    followLatest.current = true
    const chat = chatRef.current
    if (chat) chat.scrollTop = chat.scrollHeight
  }, [entries[0]?.id])

  useLayoutEffect(() => {
    const chat = chatRef.current
    const content = contentRef.current
    if (!chat || !content) return
    // Track layout changes, including streamed Markdown, images and composer resizing.
    const observer = new ResizeObserver(() => {
      if (followLatest.current) chat.scrollTop = chat.scrollHeight
    })
    observer.observe(chat)
    observer.observe(content)
    return () => observer.disconnect()
  }, [])
  const { send, stop, pendingConfirm, resolveConfirm, pendingAsk, resolveAsk } = useChatStream({
    projectId, onRefresh, onUnauthorized,
  })

  const confirmInfo = useMemo(() => (pendingConfirm ? parseDetail(pendingConfirm.detail) : {}), [pendingConfirm])

  const currentModelLabel = useMemo(() => {
    if (llmSettings) {
      if (llmSettings.edge_mode === 'local') return `本地 · ${llmSettings.edge_model}`
      const provider = llmSettings.providers.find((p) => p.id === llmSettings.provider)
      const item = provider?.models.find((m) => m.id === llmSettings.model)
      if (llmSettings.edge_mode === 'hybrid') return `混合 · ${item?.label || llmSettings.model}`
      if (item) return item.label || item.id
    }
    return model || '选择模型'
  }, [llmSettings, model])

  const currentProviderHasKey = useMemo(() => {
    if (!llmSettings || llmSettings.edge_mode === 'local') return true
    const provider = llmSettings.providers.find((p) => p.id === llmSettings.provider)
    return provider ? provider.has_api_key !== false : true
  }, [llmSettings])

  useEffect(() => {
    let active = true
    endpoints
      .settings()
      .then((data) => {
        if (active) setLlmSettings(data)
      })
      .catch(() => {
        /* 模型展示名加载失败时回退为模型 ID */
      })
    return () => {
      active = false
    }
  }, [model])

  useEffect(() => {
    setAskAnswer('')
  }, [pendingAsk?.id])

  const attachImageDataUrl = async (pid: string, dataUrl: string) => {
    setUploadingAttach(true)
    try {
      const blob = await (await fetch(dataUrl)).blob()
      const file = new File([blob], 'sample-review.png', { type: blob.type || 'image/png' })
      const data = await uploadAttachment(pid, file)
      setAttachments((prev) =>
        prev.length >= 8
          ? prev
          : [
              ...prev,
              {
                file_id: data.file_id,
                name: data.name || file.name,
                preview: endpoints.uploadRawUrl(pid, data.file_id),
              },
            ],
      )
      onRefresh?.()
    } catch (e) {
      message.error((e as Error).message || '复核图片上传失败')
    } finally {
      setUploadingAttach(false)
    }
  }

  useImperativeHandle(reviewComposer, () => (prompt: string, image: string) => {
    if (!multimodal) throw new Error('当前模型不支持图片输入')
    if (busy || uploadingAttach) throw new Error('请等待当前对话或上传完成')
    if (!projectId) throw new Error('请先打开项目，再附图复核')
    if (text.trim() || attachments.length) throw new Error('请先处理聊天框中的草稿或附件')
    setText(prompt)
    void attachImageDataUrl(projectId, image)
  }, [multimodal, busy, uploadingAttach, projectId, text, attachments])

  useImperativeHandle(draftRef, () => ({
    addAttachment: (attachment: ChatAttachment) => {
      if (attachments.some((a) => a.file_id === attachment.file_id)) {
        message.info('该附件已在聊天框中')
        return false
      }
      if (attachments.length >= 8) {
        message.warning('单次最多添加 8 个附件')
        return false
      }
      setAttachments((prev) =>
        prev.some((a) => a.file_id === attachment.file_id) || prev.length >= 8 ? prev : [...prev, attachment],
      )
      return true
    },
  }), [attachments])

  const submit = () => {
    const value = text.trim()
    if ((!value && attachments.length === 0) || busy) return
    if (uploadingAttach) {
      message.info('附件上传中，请稍候再发送')
      return
    }
    followLatest.current = true
    const sendingAttachments = attachments
    setText('')
    setAttachments([])
    void send(value, sendingAttachments.length ? sendingAttachments : undefined)
  }

  const pickAttachments = async (files: FileList | File[] | null) => {
    if (!files || files.length === 0) return
    if (!projectId) {
      message.warning('请先打开项目，再上传附件')
      return
    }
    const remaining = 8 - attachments.length
    if (remaining <= 0) {
      message.warning('单次最多添加 8 个附件')
      return
    }
    const picked = Array.from(files).slice(0, remaining)
    setUploadingAttach(true)
    let added = 0
    for (const file of picked) {
      if (file.size > 20 * 1024 * 1024) {
        message.warning(`附件过大（>20MB）：${file.name}`)
        continue
      }
      try {
        const data = await uploadAttachment(projectId, file)
        const preview = IMAGE_EXTS.has((data.ext || '').toLowerCase())
          ? endpoints.uploadRawUrl(projectId, data.file_id)
          : undefined
        setAttachments((prev) =>
          prev.length >= 8 ? prev : [...prev, { file_id: data.file_id, name: data.name || file.name, preview }],
        )
        added += 1
      } catch (e) {
        message.error((e as Error).message || `上传失败：${file.name}`)
      }
    }
    if (added > 0) {
      message.success(`已添加 ${added} 个附件`)
      onRefresh?.()
    }
    setUploadingAttach(false)
    if (fileRef.current) fileRef.current.value = ''
  }

  const pickImages = async (files: FileList | File[] | null) => {
    if (!files || files.length === 0) return
    if (!projectId) {
      message.warning('请先打开项目，再添加图片')
      return
    }
    const remaining = 8 - attachments.length
    if (remaining <= 0) {
      message.warning('单次最多添加 8 个附件')
      return
    }
    const picked = Array.from(files).slice(0, remaining)
    setUploadingAttach(true)
    let added = 0
    for (const file of picked) {
      const ext = `.${(file.name.split('.').pop() || '').toLowerCase()}`
      if (!IMAGE_EXTS.has(ext)) {
        message.warning(`跳过不支持的图片类型：${file.name}`)
        continue
      }
      if (file.size > 20 * 1024 * 1024) {
        message.warning(`图片过大（>20MB）：${file.name}`)
        continue
      }
      try {
        const data = await uploadAttachment(projectId, file)
        setAttachments((prev) =>
          prev.length >= 8
            ? prev
            : [
                ...prev,
                {
                  file_id: data.file_id,
                  name: data.name || file.name,
                  preview: endpoints.uploadRawUrl(projectId, data.file_id),
                },
              ],
        )
        added += 1
      } catch (e) {
        message.error((e as Error).message || `图片上传失败：${file.name}`)
      }
    }
    if (added > 0) {
      message.success(`已添加 ${added} 张图片`)
      onRefresh?.()
    }
    setUploadingAttach(false)
    if (imageRef.current) imageRef.current.value = ''
  }

  const openModelMenu = async () => {
    if (modelMenuOpen) {
      setModelMenuOpen(false)
      return
    }
    try {
      const data = await endpoints.settings()
      setLlmSettings(data)
      setModelMenuOpen(true)
    } catch (e) {
      if ((e as Error).message === 'unauthorized') onUnauthorized()
      else message.error((e as Error).message || '加载模型列表失败')
    }
  }

  const switchModel = async (provider: string, modelId: string) => {
    try {
      const updated = await endpoints.updateSettings({ provider, model: modelId })
      setLlmSettings((prev) =>
        prev
          ? {
              ...prev,
              provider: updated.provider,
              model: updated.model,
              multimodal: updated.multimodal,
            }
          : prev,
      )
      setModelMenuOpen(false)
      message.success(`已切换模型：${modelId}`)
      onModelChanged?.()
    } catch (e) {
      if ((e as Error).message === 'unauthorized') onUnauthorized()
      else message.error((e as Error).message || '切换模型失败')
    }
  }

  const suggestions = [
    '梳理检测需求与缺失项',
    '设计一个缺陷检测方案',
    '采集样图并试跑推理',
    '查看项目状态与下一步建议',
    '生成部署验收包',
  ]

  return (
    <section className="chat-panel">
      {todos.length > 0 && (
        <div className="todo-strip">
          <div className="todo-strip-label">任务</div>
          <div className="todo-strip-list">
            {todos.map((t, idx) => {
              const label = t.content || t.title || `任务 ${idx + 1}`
              const icon = t.status === 'done' ? '✓' : t.status === 'doing' ? '◐' : t.status === 'skipped' ? '–' : '○'
              const color = t.status === 'done' ? '#4ade80' : t.status === 'doing' ? '#ffb454' : '#8b93a7'
              return (
                <div key={t.id || idx} className="todo-strip-item" style={{ color }}>
                  <span>{icon}</span>
                  <span style={{ textDecoration: t.status === 'skipped' ? 'line-through' : 'none' }}>{label}</span>
                </div>
              )
            })}
          </div>
        </div>
      )}

      <div
        className="chat-body"
        ref={chatRef}
        onScroll={({ currentTarget: chat }) => {
          followLatest.current = chat.scrollHeight - chat.clientHeight - chat.scrollTop <= 24
        }}
      >
        <div className="chat-content" ref={contentRef}>
        {entries.length === 0 && (
          <div className="chat-hero">
            <img src="/luna-logo.webp" className="hero-mark-img" alt="露娜" />
            <h1>露娜工业智能体</h1>
            <div className="hero-suggestions">
              {suggestions.map((s) => (
                <button type="button" key={s} className="suggestion-chip" onClick={() => void send(s)} disabled={busy}>
                  {s}
                </button>
              ))}
            </div>
          </div>
        )}
        {entries.map((entry) => {
          if (entry.kind === 'note') {
            return (
              <div key={entry.id} className={`note-row ${entry.level === 'error' ? 'error' : ''}`}>
                {entry.text}
              </div>
            )
          }
          if (entry.kind === 'tool') {
            const cls = entry.status === 'pending' ? 'pending' : entry.status === 'success' ? 'success' : 'failed'
            const label = entry.status === 'pending' ? '执行中' : entry.status === 'success' ? '成功' : entry.status === 'interrupted' ? '已中断' : '失败'
            return (
              <div key={entry.id} className="tool-row">
                <span className={cls}>●</span>
                <span className="name">{entry.name}</span>
                <span className={cls}>{label}</span>
                <span style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{entry.args}</span>
              </div>
            )
          }
          return (
            <div key={entry.id} className={`msg-row ${entry.role}`}>
              <div className="bubble">
                {entry.reasoning && (
                  <details className="reasoning">
                    <summary>思考过程</summary>
                    {entry.reasoning}
                  </details>
                )}
                {entry.role === 'assistant' ? (
                  <div
                    className="md"
                    onClick={(e) => {
                      const target = e.target as HTMLElement
                      if (target.tagName === 'IMG') {
                        const src = target.getAttribute('src')
                        if (src) setPreviewImage(src)
                      }
                    }}
                    dangerouslySetInnerHTML={{ __html: renderMarkdownHtml(entry.content) }}
                  />
                ) : (
                  <div>
                    {entry.images && entry.images.length > 0 && (
                      <div className="thumb-grid" style={{ marginTop: 0, marginBottom: entry.content ? 6 : 0 }}>
                        {entry.images.map((url, idx) => (
                          <div key={`${entry.id}_img_${idx}`} className="thumb-card">
                            <img src={url} alt={`上传图片 ${idx + 1}`} style={{ maxHeight: 120, objectFit: 'cover' }} />
                          </div>
                        ))}
                      </div>
                    )}
                    {entry.attachments && entry.attachments.length > 0 && (
                      <div className="msg-attachments">
                        {entry.attachments.map((a) => (
                          <span key={a.file_id} className="attach-chip">
                            <PaperClipOutlined /> {a.name || a.file_id}
                          </span>
                        ))}
                      </div>
                    )}
                    {entry.content && <div>{entry.content}</div>}
                  </div>
                )}
              </div>
            </div>
          )
        })}
        </div>
      </div>

      <div className="composer-wrap">
        <div className="composer-card">
          {attachments.some((a) => a.preview) && (
            <div className="composer-thumbs">
              {attachments
                .filter((a) => a.preview)
                .map((a, idx) => (
                  <div key={a.file_id} className="composer-thumb" title={a.name || a.file_id}>
                    <img src={a.preview} alt={`待发送图片 ${idx + 1}`} />
                    <button
                      type="button"
                      className="thumb-remove"
                      onClick={() => setAttachments((prev) => prev.filter((x) => x.file_id !== a.file_id))}
                    >
                      ×
                    </button>
                  </div>
                ))}
            </div>
          )}
          {attachments.some((a) => !a.preview) && (
            <div className="composer-attachments">
              {attachments
                .filter((a) => !a.preview)
                .map((a) => (
                  <span key={a.file_id} className="attach-chip">
                    <PaperClipOutlined /> {a.name || a.file_id}
                    <button
                      type="button"
                      aria-label="移除附件"
                      onClick={() => setAttachments((prev) => prev.filter((x) => x.file_id !== a.file_id))}
                    >
                      ×
                    </button>
                  </span>
                ))}
            </div>
          )}
          <Input.TextArea
            className="composer-input"
            variant="borderless"
            value={text}
            onChange={(e) => setText(e.target.value)}
            autoSize={{ minRows: 2, maxRows: 8 }}
            placeholder="随便问点什么，/ 可查看命令，@ 可添加上下文…"
            onKeyDown={(e) => {
              if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault()
                submit()
              }
            }}
          />
          <div className="composer-toolbar">
            <div className="composer-tools">
              <input
                ref={imageRef}
                type="file"
                accept="image/png,image/jpeg,image/webp,image/gif"
                multiple
                style={{ display: 'none' }}
                onChange={(e) => void pickImages(e.target.files)}
              />
              <button
                type="button"
                className="plus-btn"
                title="添加图片"
                aria-label="添加图片"
                onClick={() => imageRef.current?.click()}
                disabled={busy || uploadingAttach}
              >
                +
              </button>
              <input
                ref={fileRef}
                type="file"
                accept=".pdf,.docx,.md,.txt,.json,.yaml,.yml,.csv,.log,.xml,.html,.png,.jpg,.jpeg,.webp,.gif"
                multiple
                style={{ display: 'none' }}
                onChange={(e) => void pickAttachments(e.target.files)}
              />
              <button
                type="button"
                className={`plus-btn attach-btn ${uploadingAttach ? 'uploading' : ''}`}
                title="上传附件"
                aria-label="上传附件"
                onClick={() => {
                  if (!projectId) {
                    message.warning('请先在左侧选择或新建项目，再上传附件')
                    return
                  }
                  fileRef.current?.click()
                }}
                disabled={busy || uploadingAttach}
              >
                <PaperClipOutlined />
              </button>
              <VoiceInput
                onText={(t) => setText((v) => (v ? v + t : t))}
                disabled={busy}
              />
              <select
                className="composer-select phase-select"
                value={phase === 'plan' ? 'plan' : 'execute'}
                onChange={(e) => onPhaseChange?.(e.target.value as 'plan' | 'execute')}
                title="规划 / 执行模式"
              >
                <option value="execute">执行</option>
                <option value="plan">规划</option>
              </select>
              <div className="model-picker">
                <button
                  type="button"
                  className={`composer-select model-btn ${currentProviderHasKey ? '' : 'no-key'}`}
                  disabled={llmSettings?.edge_mode === 'local'}
                  title={llmSettings?.edge_mode === 'local' ? '本地模型由启动配置指定' : undefined}
                  onClick={() => void openModelMenu()}
                >
                  <span className={`model-dot ${multimodal ? 'mm' : ''}`} />
                  <span className="model-text">{currentModelLabel}</span>
                  {llmSettings?.edge_mode !== 'local' && <span className="chevron">▾</span>}
                </button>
                {modelMenuOpen && llmSettings && (
                  <div className="model-menu">
                    {llmSettings.providers.map((provider) => (
                      <div key={provider.id} className="model-menu-group">
                        <div className="model-menu-head">{provider.id}</div>
                        {provider.models.map((m) => {
                          const missingKey = provider.has_api_key === false
                          return (
                            <button
                              type="button"
                              key={`${provider.id}/${m.id}`}
                              className={`model-item ${llmSettings.provider === provider.id && llmSettings.model === m.id ? 'active' : ''} ${missingKey ? 'no-key' : ''}`}
                              title={missingKey ? `${m.id}（未配置 API Key）` : m.id}
                              onClick={() => void switchModel(provider.id, m.id)}
                            >
                              <span>{m.label || m.id}</span>
                            </button>
                          )
                        })}
                      </div>
                    ))}
                    <button
                      type="button"
                      className="model-item config"
                      onClick={() => {
                        setModelMenuOpen(false)
                        onOpenSettings?.()
                      }}
                    >
                      模型与密钥设置…
                    </button>
                  </div>
                )}
              </div>
            </div>
            <div className="composer-right">
              <button
                type="button"
                className="composer-text-btn"
                onClick={onOpenSessions}
                disabled={!onOpenSessions || busy}
              >
                会话记录
              </button>
              <button
                type="button"
                className="composer-text-btn"
                onClick={onClearHistory}
                disabled={!onClearHistory || busy || entries.length === 0}
              >
                清空对话
              </button>
            {busy ? (
              <button type="button" className="send-btn stop" onClick={stop} title="停止" aria-label="停止">■</button>
            ) : (
                <button
                  type="button"
                  className="send-btn"
                  title="发送 (Enter)"
                  aria-label="发送"
                  onClick={submit}
                  disabled={(!text.trim() && attachments.length === 0) || uploadingAttach}
                >
                  ↑
                </button>
              )}
            </div>
          </div>
        </div>
      </div>

      <Modal
        open={!!previewImage}
        title="图片预览"
        footer={null}
        onCancel={() => setPreviewImage(null)}
        width="90vw"
        centered
      >
        {previewImage && (
          <div style={{ textAlign: 'center' }}>
            <img
              src={previewImage}
              alt="图片预览"
              style={{ maxWidth: '100%', maxHeight: '82vh', objectFit: 'contain', borderRadius: 6 }}
            />
          </div>
        )}
      </Modal>

      <Modal
        open={!!pendingAsk}
        title="确认 / 补充"
        okText="提交"
        cancelText="跳过"
        onOk={() => void resolveAsk(askAnswer.trim(), !askAnswer.trim())}
        onCancel={() => void resolveAsk(null, true)}
        width={560}
      >
        <div style={{ marginBottom: 10, whiteSpace: 'pre-wrap' }}>{pendingAsk?.question}</div>
        {pendingAsk && pendingAsk.options.length > 0 && (
          <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', marginBottom: 10 }}>
            {pendingAsk.options.map((opt) => (
              <Button key={opt} size="small" type={askAnswer === opt ? 'primary' : 'default'} onClick={() => setAskAnswer(opt)}>
                {opt}
              </Button>
            ))}
          </div>
        )}
        <Input.TextArea rows={3} value={askAnswer} onChange={(e) => setAskAnswer(e.target.value)} placeholder="选择或输入回答" />
        <div className="muted" style={{ marginTop: 8 }}>120 秒未响应将跳过。</div>
      </Modal>

      <Modal
        open={!!pendingConfirm}
        title={`审批：${pendingConfirm?.name || ''}`}
        okText="批准"
        cancelText="拒绝"
        onOk={() => void resolveConfirm(true)}
        onCancel={() => void resolveConfirm(false)}
        width={640}
      >
        {confirmInfo.risk && (
          <div style={{ marginBottom: 10 }}>
            <Tag color="orange">风险等级：{String(confirmInfo.risk.level || '-')}</Tag>
            {confirmInfo.risk.why ? <span className="muted">{String(confirmInfo.risk.why)}</span> : null}
            {Array.isArray(confirmInfo.risk.sensitive_fields) && (confirmInfo.risk.sensitive_fields as unknown[]).length > 0 && (
              <div style={{ marginTop: 6 }}>
                <Tag color="red">敏感字段：{(confirmInfo.risk.sensitive_fields as unknown[]).join(', ')}</Tag>
              </div>
            )}
          </div>
        )}
        <pre className="code" style={{ maxHeight: 320, overflow: 'auto' }}>
          {JSON.stringify(confirmInfo.args || pendingConfirm?.detail || '', null, 2)}
        </pre>
        {confirmInfo.sessionApproval && (
          <div className="muted" style={{ marginTop: 8 }}>
            仅本会话内同一只读工具、相同参数可复用批准。更换查询、加载会话或修改服务配置后将重新询问。
          </div>
        )}
        <div className="muted" style={{ marginTop: 8 }}>
          60 秒未响应自动拒绝。
        </div>
      </Modal>
    </section>
  )
}

import { useCallback, useEffect, useRef, useState } from 'react'
import { Button, Modal, Popconfirm, Tag, message } from 'antd'
import { endpoints, uploadAttachment } from '../api/endpoints'
import type { UploadItem } from '../api/endpoints'
import type { ChatAttachment } from '../store/chat'

interface Props {
  projectId: string | null
  refreshTick: number
  onRefresh: () => void
  onUnauthorized: () => void
  onReference?: (attachment: ChatAttachment) => boolean
}

const IMAGE_EXTS = new Set(['.png', '.jpg', '.jpeg', '.webp', '.gif'])
const ACCEPT = '.md,.txt,.pdf,.docx,.csv,.json,.yaml,.yml,.xml,.html,.py,.js,.ts,.c,.cpp,.h,.java,.go,.rs,.sh,.bat,.ini,.toml,.png,.jpg,.jpeg,.webp,.gif'

function formatSize(size: number): string {
  if (!Number.isFinite(size) || size <= 0) return '0 B'
  if (size < 1024) return `${size} B`
  if (size < 1024 * 1024) return `${(size / 1024).toFixed(1)} KB`
  return `${(size / 1024 / 1024).toFixed(2)} MB`
}

export function AttachmentsTab({ projectId, refreshTick, onRefresh, onUnauthorized, onReference }: Props) {
  const [items, setItems] = useState<UploadItem[]>([])
  const [loading, setLoading] = useState(false)
  const [uploading, setUploading] = useState(false)
  const [preview, setPreview] = useState<{
    item: UploadItem
    content?: string
    loading?: boolean
  } | null>(null)
  const inputRef = useRef<HTMLInputElement | null>(null)

  const handleErr = useCallback((e: unknown) => {
    const err = e as Error & { status?: number }
    if (err.status === 401) onUnauthorized()
    else message.error(err.message || '附件操作失败')
  }, [onUnauthorized])

  const load = useCallback(async () => {
    if (!projectId) {
      setItems([])
      return
    }
    setLoading(true)
    try {
      const data = await endpoints.uploads(projectId)
      setItems(data.uploads || [])
    } catch (e) {
      handleErr(e)
    } finally {
      setLoading(false)
    }
  }, [projectId, handleErr])

  useEffect(() => {
    setPreview(null)
    void load()
  }, [load, refreshTick])

  const doUpload = async (file?: File) => {
    if (!projectId) return message.warning('请先选择或新建项目')
    if (!file) return
    setUploading(true)
    try {
      const data = await uploadAttachment(projectId, file)
      message.success(`已上传附件：${data.name}`)
      await load()
      onRefresh()
    } catch (e) {
      handleErr(e)
    } finally {
      setUploading(false)
      if (inputRef.current) inputRef.current.value = ''
    }
  }

  const openPreview = async (item: UploadItem) => {
    if (!projectId) return
    if (IMAGE_EXTS.has(item.ext.toLowerCase())) {
      setPreview({ item })
      return
    }
    setPreview({ item, loading: true })
    try {
      const data = await endpoints.uploadText(projectId, item.file_id)
      setPreview({ item, content: data.content, loading: false })
    } catch (e) {
      setPreview({ item, content: item.preview || '暂无可预览文本', loading: false })
      handleErr(e)
    }
  }

  const remove = async (item: UploadItem) => {
    if (!projectId) return
    try {
      await endpoints.deleteUpload(projectId, item.file_id)
      message.success('已删除附件')
      if (preview?.item.file_id === item.file_id) setPreview(null)
      await load()
      onRefresh()
    } catch (e) {
      handleErr(e)
    }
  }

  return (
    <div>
      <div className="panel-head">
        <h2 style={{ margin: 0 }}>附件</h2>
        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <span className="muted" style={{ fontSize: 11 }}>{items.length} 个</span>
          <Button size="small" loading={uploading} disabled={!projectId} onClick={() => inputRef.current?.click()}>
            上传附件
          </Button>
          <input
            ref={inputRef}
            type="file"
            accept={ACCEPT}
            style={{ display: 'none' }}
            onChange={(e) => void doUpload(e.target.files?.[0])}
          />
        </div>
      </div>

      {!projectId ? (
        <div className="muted">请先选择或新建项目。</div>
      ) : loading ? (
        <div className="muted">加载中…</div>
      ) : items.length === 0 ? (
        <div className="muted">
          当前项目还没有上传附件。可在聊天输入栏点 + 或回形针上传，或点右上角“上传附件”。
        </div>
      ) : (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
          {items.map((item) => {
            const isImage = IMAGE_EXTS.has(item.ext.toLowerCase())
            const rawUrl = endpoints.uploadRawUrl(projectId, item.file_id)
            const downloadUrl = endpoints.uploadRawUrl(projectId, item.file_id, true)
            return (
              <div
                key={item.file_id}
                style={{
                  border: '1px solid var(--border)',
                  borderRadius: 8,
                  padding: 10,
                  background: '#131519',
                }}
              >
                <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                  <div style={{ flex: 1, minWidth: 0 }}>
                    <div
                      title={item.name}
                      style={{
                        fontSize: 13,
                        fontWeight: 600,
                        overflow: 'hidden',
                        textOverflow: 'ellipsis',
                        whiteSpace: 'nowrap',
                      }}
                    >
                      {item.name}
                    </div>
                    <div style={{ fontSize: 11, color: 'var(--dim)', marginTop: 2 }}>
                      {formatSize(item.size)} · {item.chars} 字
                    </div>
                  </div>
                  <Tag style={{ marginInlineEnd: 0 }}>
                    {(item.ext.replace('.', '') || 'FILE').toUpperCase()}
                  </Tag>
                </div>

                {isImage ? (
                  <img
                    src={rawUrl}
                    alt={item.name}
                    onClick={() => void openPreview(item)}
                    style={{
                      display: 'block',
                      maxWidth: '100%',
                      maxHeight: 160,
                      objectFit: 'contain',
                      marginTop: 8,
                      borderRadius: 6,
                      background: '#fff',
                      cursor: 'zoom-in',
                    }}
                  />
                ) : item.preview ? (
                  <div
                    style={{
                      fontSize: 12,
                      color: 'var(--text-2)',
                      lineHeight: 1.6,
                      marginTop: 8,
                      whiteSpace: 'pre-wrap',
                      overflowWrap: 'anywhere',
                      maxHeight: 54,
                      overflow: 'hidden',
                    }}
                  >
                    {item.preview}
                  </div>
                ) : null}

                <div style={{ display: 'flex', gap: 8, marginTop: 8, flexWrap: 'wrap' }}>
                  {onReference && (
                    <Button
                      size="small"
                      title="加入聊天输入栏，随下一条消息一起发送"
                      onClick={() => {
                        const ok = onReference({
                          file_id: item.file_id,
                          name: item.name,
                          preview: isImage ? rawUrl : undefined,
                        })
                        if (ok) message.success('已加入聊天输入栏')
                      }}
                    >
                      引用到对话
                    </Button>
                  )}
                  <Button size="small" onClick={() => void openPreview(item)}>查看</Button>
                  <Button size="small" href={downloadUrl}>下载</Button>
                  <Popconfirm title="删除这个附件？" okText="删除" cancelText="取消" onConfirm={() => void remove(item)}>
                    <Button size="small" danger>删除</Button>
                  </Popconfirm>
                </div>
              </div>
            )
          })}
        </div>
      )}

      <Modal
        open={!!preview}
        title={preview?.item.name || '附件预览'}
        footer={
          preview && projectId ? (
            <Button href={endpoints.uploadRawUrl(projectId, preview.item.file_id, true)}>下载原文件</Button>
          ) : null
        }
        onCancel={() => setPreview(null)}
        width={preview && IMAGE_EXTS.has(preview.item.ext.toLowerCase()) ? 900 : 760}
        centered
      >
        {preview && (IMAGE_EXTS.has(preview.item.ext.toLowerCase()) ? (
          <div style={{ textAlign: 'center' }}>
            <img
              src={endpoints.uploadRawUrl(projectId || '', preview.item.file_id)}
              alt={preview.item.name}
              style={{ maxWidth: '100%', maxHeight: '75vh', objectFit: 'contain', borderRadius: 6 }}
            />
          </div>
        ) : preview.loading ? (
          <div className="muted">加载中…</div>
        ) : (
          <div
            style={{
              whiteSpace: 'pre-wrap',
              overflowWrap: 'anywhere',
              maxHeight: '70vh',
              overflowY: 'auto',
              lineHeight: 1.7,
              fontSize: 13,
              color: 'var(--text-2)',
            }}
          >
            {preview.content || preview.item.preview || '暂无可预览文本'}
          </div>
        ))}
      </Modal>
    </div>
  )
}

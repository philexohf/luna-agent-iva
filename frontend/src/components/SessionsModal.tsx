import { useCallback, useEffect, useState } from 'react'
import { Button, Input, Modal, message } from 'antd'
import { endpoints, exportSessionMarkdown } from '../api/endpoints'
import type { SessionSummary } from '../api/types'
import { useChatStore } from '../store/chat'
import { SessionSearch } from './SessionSearch'

interface Props {
  open: boolean
  projectId: string | null
  onClose: () => void
  onUnauthorized: () => void
}

export function SessionsModal({ open, projectId, onClose, onUnauthorized }: Props) {
  const [query, setQuery] = useState('')
  const [sessions, setSessions] = useState<SessionSummary[]>([])
  const [name, setName] = useState('')
  const [busy, setBusy] = useState(false)
  const [exportingId, setExportingId] = useState<string | null>(null)

  const handleErr = useCallback(
    (e: unknown) => {
      const err = e as Error & { status?: number }
      if (err.status === 401) onUnauthorized()
      else message.error(err.message || '操作失败')
    },
    [onUnauthorized],
  )

  const loadList = useCallback(async () => {
    if (!projectId) {
      setSessions([])
      return
    }
    try {
      const data = await endpoints.sessions(projectId)
      setSessions(data.sessions)
    } catch (e) {
      handleErr(e)
    }
  }, [projectId, handleErr])

  useEffect(() => {
    if (!open) return
    setName('')
    setQuery('')
    void loadList()
  }, [open, loadList])

  const saveSession = async () => {
    if (!projectId) return message.warning('请先打开项目')
    setBusy(true)
    try {
      await endpoints.saveSession(projectId, name.trim() || '会话')
      setQuery('')
      setName('')
      message.success('会话已保存')
      await loadList()
    } catch (e) {
      handleErr(e)
    } finally {
      setBusy(false)
    }
  }

  const loadSession = async (sid: string) => {
    if (!projectId) return
    try {
      const data = await endpoints.loadSession(sid, projectId)
      useChatStore.getState().loadMessages(data.messages as Array<{ role: string; content: unknown }>)
      message.success('已加载会话')
      onClose()
    } catch (e) {
      handleErr(e)
    }
  }

  const exportSession = async (sid: string, sessionName: string) => {
    if (!projectId) return
    setExportingId(sid)
    try {
      const markdown = await exportSessionMarkdown(sid, projectId)
      const blob = new Blob([markdown], { type: 'text/markdown;charset=utf-8' })
      const url = URL.createObjectURL(blob)
      const link = document.createElement('a')
      link.href = url
      link.download = `${(sessionName || '会话').replace(/[\\/:*?"<>|]+/g, '_')}.md`
      document.body.appendChild(link)
      link.click()
      link.remove()
      window.setTimeout(() => URL.revokeObjectURL(url), 1000)
      message.success('已导出 Markdown')
    } catch (e) {
      handleErr(e)
    } finally {
      setExportingId(null)
    }
  }

  const deleteSession = async (sid: string) => {
    if (!projectId) return
    try {
      await endpoints.deleteSession(sid, projectId)
      await loadList()
    } catch (e) {
      handleErr(e)
    }
  }

  return (
    <Modal open={open} title="会话记录" footer={null} onCancel={onClose} width={560}>
      <div style={{ display: 'flex', gap: 6, marginBottom: 10 }}>
        <Input placeholder="快照名称" value={name} onChange={(e) => setName(e.target.value)} />
        <Button type="primary" loading={busy} onClick={() => void saveSession()} disabled={!projectId}>
          保存
        </Button>
      </div>
      <Input allowClear maxLength={128} disabled={!projectId} style={{ marginBottom: 10 }}
        placeholder="搜索已保存的标题、对话和工具名" value={query} onChange={e => setQuery(e.target.value)} />
      {open && projectId && query.trim() ? (
        <SessionSearch key={projectId + ':' + query.trim()} pid={projectId} query={query.trim()} onError={handleErr} />
      ) : <div className="sol-list">
        {!projectId && <div className="muted">请先打开项目</div>}
        {projectId && sessions.length === 0 && <div className="muted">暂无会话</div>}
        {sessions.map((s) => (
          <div key={s.id} className="sol-item" style={{ cursor: 'default' }}>
            <span style={{ cursor: 'pointer', flex: 1, minWidth: 0 }} onClick={() => void loadSession(s.id)}>
              {s.name} <span className="muted">({s.message_count} 条)</span>
            </span>
            <div style={{ display: 'flex', gap: 6, flexShrink: 0 }}>
              <Button
                size="small"
                loading={exportingId === s.id}
                onClick={() => void exportSession(s.id, s.name)}
              >
                导出 MD
              </Button>
              <Button size="small" danger onClick={() => void deleteSession(s.id)}>
                删除
              </Button>
            </div>
          </div>
        ))}
      </div>}
    </Modal>
  )
}

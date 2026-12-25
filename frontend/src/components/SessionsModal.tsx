import { useCallback, useEffect, useState } from 'react'
import { Button, Input, Modal, message } from 'antd'
import { endpoints } from '../api/endpoints'
import type { SessionSummary } from '../api/types'
import { useChatStore } from '../store/chat'

interface Props {
  open: boolean
  projectId: string | null
  onClose: () => void
  onUnauthorized: () => void
}

export function SessionsModal({ open, projectId, onClose, onUnauthorized }: Props) {
  const [sessions, setSessions] = useState<SessionSummary[]>([])
  const [name, setName] = useState('')
  const [busy, setBusy] = useState(false)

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
    void loadList()
  }, [open, loadList])

  const saveSession = async () => {
    if (!projectId) return message.warning('请先打开项目')
    setBusy(true)
    try {
      await endpoints.saveSession(projectId, name.trim() || '快照')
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
    <Modal open={open} title="会话记录" footer={null} onCancel={onClose} width={520}>
      <div style={{ display: 'flex', gap: 6, marginBottom: 10 }}>
        <Input placeholder="快照名称" value={name} onChange={(e) => setName(e.target.value)} />
        <Button type="primary" loading={busy} onClick={() => void saveSession()} disabled={!projectId}>
          保存
        </Button>
      </div>
      <div className="sol-list">
        {!projectId && <div className="muted">请先打开项目</div>}
        {projectId && sessions.length === 0 && <div className="muted">暂无会话</div>}
        {sessions.map((s) => (
          <div key={s.id} className="sol-item" style={{ cursor: 'default' }}>
            <span style={{ cursor: 'pointer' }} onClick={() => void loadSession(s.id)}>
              {s.name} <span className="muted">({s.message_count} 条)</span>
            </span>
            <Button size="small" danger onClick={() => void deleteSession(s.id)}>
              删除
            </Button>
          </div>
        ))}
      </div>
    </Modal>
  )
}

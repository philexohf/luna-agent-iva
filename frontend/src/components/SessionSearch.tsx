import { useEffect, useState } from 'react'
import { Button } from 'antd'
import { endpoints } from '../api/endpoints'
import type { SessionHit } from '../api/types'

type Props = {
  pid: string
  query: string
  onError: (error: unknown) => void
}

const roles = { title: '标题', user: '用户', assistant: '露娜' }

function Preview({ pid, hit, onError }: Omit<Props, 'query'> & { hit: SessionHit }) {
  const [offset, setOffset] = useState(hit.offset)
  const [page, setPage] = useState<{ text: string; next_offset: number | null } | null>(null)
  useEffect(() => {
    let active = true
    setPage(null)
    endpoints.readSessionMessage(pid, hit.session_id, hit.number, offset)
      .then(data => { if (active) setPage(data) })
      .catch(error => { if (active) onError(error) })
    return () => { active = false }
  }, [pid, hit, offset, onError])
  if (!page) return null
  return (
    <div>
      <p style={{ whiteSpace: 'pre-wrap' }}>{page.text}</p>
      {offset > 0 && <Button size="small" onClick={() => setOffset(Math.max(0, offset - 2000))}>上一段</Button>}
      {page.next_offset !== null &&
        <Button size="small" onClick={() => setOffset(page.next_offset ?? 0)}>下一段</Button>}
    </div>
  )
}

export function SessionSearch({ pid, query, onError }: Props) {
  const [hits, setHits] = useState<SessionHit[] | null>(null)
  const [selected, setSelected] = useState<SessionHit | null>(null)
  const [failed, setFailed] = useState(false)
  useEffect(() => {
    let active = true
    const timer = window.setTimeout(() => {
      endpoints.searchSessions(pid, query)
        .then(data => { if (active) setHits(data.hits) })
        .catch(error => {
          if (active) {
            setFailed(true)
            onError(error)
          }
        })
    }, 250)
    return () => {
      active = false
      window.clearTimeout(timer)
    }
  }, [pid, query, onError])

  if (failed) return <div role="alert">搜索失败，请重新输入关键词</div>
  if (!hits) return <div role="status">正在搜索…</div>
  if (!hits.length) return <div role="status">已保存的会话中未找到匹配内容</div>
  return (
    <div style={{ maxHeight: '50vh', overflowY: 'auto', overflowWrap: 'anywhere' }}>
      <div className="muted">{hits.length === 50 ? '显示最近 50 条匹配' : hits.length + ' 条匹配'} · 预览不会切换会话</div>
      {hits.map(hit => (
        <article key={hit.session_id + ':' + hit.number} style={{ padding: '10px 0' }}>
          <strong>{hit.name}</strong> · {roles[hit.role]} {hit.number || ''} · {hit.updated_at.slice(0, 10)}
          <div>{hit.offset > 0 && '…'}{hit.before}<mark>{hit.match}</mark>{hit.after}</div>
          <Button size="small" type="link" onClick={() => setSelected(selected === hit ? null : hit)}>
            {selected === hit ? '收起' : '查看原文'}
          </Button>
          {selected === hit && <Preview pid={pid} hit={hit} onError={onError} />}
        </article>
      ))}
    </div>
  )
}

import { useEffect, useState } from 'react'
import { Button } from 'antd'
import { endpoints } from '../api/endpoints'
import type { SessionHit, SessionPage } from '../api/types'

type Props = {
  pid: string
  query: string
  onError: (error: unknown) => void
}

const labels = { verified: '已核验', historical: '历史版本', mentioned: '仅提及', invalid: '核验未通过' }
const roles = { title: '标题', user: '用户', assistant: '露娜' }

function Preview({ pid, hit, onError }: Omit<Props, 'query'> & { hit: SessionHit }) {
  const [offsets, setOffsets] = useState([hit.offset])
  const offset = offsets[offsets.length - 1]
  const [failed, setFailed] = useState(false)
  const [page, setPage] = useState<SessionPage | null>(null)
  useEffect(() => {
    let active = true
    setPage(null)
    setFailed(false)
    endpoints.readSessionMessage(pid, hit.session_id, hit.number, offset)
      .then(data => { if (active) setPage(data) })
      .catch(error => {
        if (active) {
          setFailed(true)
          onError(error)
        }
      })
    return () => { active = false }
  }, [pid, hit, offset, onError])
  if (failed) return <div role="alert">读取失败，请收起后重试</div>
  if (!page) return <div role="status">正在读取原文并核验引用…</div>
  return (
    <div>
      <p style={{ whiteSpace: 'pre-wrap' }}>{page.text}</p>
      {!!page.references?.length && (
        <section aria-label="工程引用" style={{ borderLeft: '2px solid currentColor', paddingLeft: 10, marginBottom: 10 }}>
          <div className="muted">仅核验引用记录，聊天中的结论仍需复核</div>
          {page.references.map(ref => (
            <div key={ref.id + ':' + ref.version} style={{ marginTop: 6 }}>
              <strong>{labels[ref.status]}</strong> <code>{ref.id}{ref.version ? ' v' + ref.version : ''}</code>
              <div>{ref.detail}</div>
            </div>
          ))}
          {page.unchecked_count > 0 && <div>本页另有 {page.unchecked_count} 条引用未核验</div>}
        </section>
      )}
      {offset > 0 && <Button size="small" onClick={() => setOffsets(offsets.length > 1
        ? offsets.slice(0, -1) : [Math.max(0, offset - 2000)])}>上一段</Button>}
      {page.next_offset !== null &&
        <Button size="small" onClick={() => setOffsets([...offsets, page.next_offset ?? 0])}>下一段</Button>}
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

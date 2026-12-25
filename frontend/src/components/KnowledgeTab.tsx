import { useCallback, useEffect, useState } from 'react'
import { Button, Input, Modal, Popconfirm, Tag, message } from 'antd'
import { endpoints } from '../api/endpoints'

interface Props {
  projectId: string | null
  refreshTick: number
  onRefresh: () => void
  onUnauthorized: () => void
}

interface Hit {
  scope: string
  section: string
  text: string
  score: number
  bm25: number
  vector: number
}

export function KnowledgeTab({ projectId, refreshTick, onRefresh, onUnauthorized }: Props) {
  const [summary, setSummary] = useState<{ global_docs: number; project_docs: number; model: string; documents: Array<{ scope: string; name: string; size: number; modified: string }> }>({
    global_docs: 0,
    project_docs: 0,
    model: '',
    documents: [],
  })
  const [addOpen, setAddOpen] = useState(false)
  const [name, setName] = useState('')
  const [scope, setScope] = useState<'project' | 'global'>('project')
  const [content, setContent] = useState('')
  const [overwrite, setOverwrite] = useState(false)
  const [query, setQuery] = useState('')
  const [hits, setHits] = useState<Hit[]>([])
  const [searching, setSearching] = useState(false)

  const handleErr = useCallback((e: unknown) => {
    const err = e as Error & { status?: number }
    if (err.status === 401) onUnauthorized()
    else message.error(err.message || '操作失败')
  }, [onUnauthorized])

  const load = useCallback(async () => {
    if (!projectId) {
      setSummary({ global_docs: 0, project_docs: 0, model: '', documents: [] })
      return
    }
    try {
      setSummary(await endpoints.knowledge(projectId))
    } catch (e) {
      handleErr(e)
    }
  }, [projectId, handleErr])

  useEffect(() => {
    void load()
  }, [load, refreshTick])

  const readFile = (file: File) => {
    const reader = new FileReader()
    reader.onload = () => {
      setContent(String(reader.result || ''))
      if (!name.trim()) setName(file.name)
    }
    reader.readAsText(file, 'utf-8')
  }

  const addDocument = async () => {
    if (!projectId && scope === 'project') return message.warning('请先打开项目')
    if (!name.trim() || !content.trim()) return message.warning('请输入文档名称与内容')
    try {
      const data = await endpoints.addKnowledge({
        name: name.trim(),
        content,
        scope,
        project_id: scope === 'project' ? projectId || undefined : undefined,
        overwrite,
      })
      message.success(`已写入 ${data.name}（${data.chunks} 个分块）`)
      setAddOpen(false)
      setName('')
      setContent('')
      setOverwrite(false)
      await load()
      onRefresh()
    } catch (e) {
      handleErr(e)
    }
  }

  const removeDoc = async (docScope: string, docName: string) => {
    if (!projectId) return
    try {
      await endpoints.deleteKnowledge(docScope, docName, projectId)
      message.success('已删除文档')
      await load()
    } catch (e) {
      handleErr(e)
    }
  }

  const doSearch = async () => {
    if (!projectId) return message.warning('请先打开项目')
    if (!query.trim()) return message.warning('请输入检索问题')
    setSearching(true)
    try {
      const data = await endpoints.searchKnowledge(query.trim(), projectId, 5)
      setHits(data.hits)
      if (!data.hits.length) message.info('未检索到相关内容')
    } catch (e) {
      handleErr(e)
    } finally {
      setSearching(false)
    }
  }

  return (
    <div>
      <div className="panel-head">
        <h2 style={{ margin: 0 }}>知识库</h2>
        <div style={{ display: 'flex', gap: 6 }}>
          <Button size="small" onClick={() => void load()}>刷新</Button>
          <Button size="small" type="primary" onClick={() => setAddOpen(true)}>添加文档</Button>
        </div>
      </div>

      <div className="stat-row">
        <div className="stat"><b>{summary.global_docs}</b>全局文档</div>
        <div className="stat"><b>{summary.project_docs}</b>项目文档</div>
        <div className="stat"><b>{summary.model}</b>检索模式</div>
      </div>

      <h3>检索测试</h3>
      <div style={{ display: 'flex', gap: 6, marginBottom: 8 }}>
        <Input value={query} onChange={(e) => setQuery(e.target.value)} placeholder="如：缺陷判定阈值怎么定 / 光照要求" onPressEnter={() => void doSearch()} />
        <Button type="primary" loading={searching} onClick={() => void doSearch()}>检索</Button>
      </div>
      {hits.map((h, i) => (
        <div key={`${h.section}_${i}`} className="card" style={{ marginBottom: 6 }}>
          <div style={{ marginBottom: 4 }}>
            <Tag color={h.scope === 'global' ? 'blue' : 'green'}>{h.scope === 'global' ? '全局' : '项目'}</Tag>
            <span className="mono" style={{ fontSize: 11 }}>{h.section}</span>
            <span className="muted" style={{ marginLeft: 8 }}>score={h.score.toFixed(4)}</span>
          </div>
          <div style={{ fontSize: 12, whiteSpace: 'pre-wrap' }}>{h.text.length > 600 ? `${h.text.slice(0, 600)}…` : h.text}</div>
        </div>
      ))}

      <h3>文档（{summary.documents.length}）</h3>
      <div className="sol-list">
        {summary.documents.map((d) => (
          <div key={`${d.scope}_${d.name}`} className="sol-item" style={{ cursor: 'default', alignItems: 'center' }}>
            <span style={{ overflow: 'hidden', textOverflow: 'ellipsis' }}>
              <Tag color={d.scope === 'global' ? 'blue' : 'green'}>{d.scope === 'global' ? '全局' : '项目'}</Tag>
              {d.name} <span className="muted">({Math.round(d.size / 1024)}KB)</span>
            </span>
            <Popconfirm title={`删除 ${d.name}？`} onConfirm={() => void removeDoc(d.scope, d.name)}>
              <Button size="small" danger>删除</Button>
            </Popconfirm>
          </div>
        ))}
        {summary.documents.length === 0 && <div className="muted">暂无知识文档，可点击“添加文档”粘贴或上传 .md/.txt。</div>}
      </div>

      <div className="muted" style={{ marginTop: 8 }}>默认 BM25；设 LUNA_RAG_MODEL 启向量检索。</div>

      <Modal open={addOpen} title="添加文档" okText="保存" onOk={() => void addDocument()} onCancel={() => setAddOpen(false)} width={680}>
        <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
          <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
            <select
              value={scope}
              onChange={(e) => setScope(e.target.value as 'project' | 'global')}
              style={{ padding: 6, background: '#11151f', color: '#e6e9f0', border: '1px solid #2a3142', borderRadius: 6 }}
            >
              <option value="project">项目知识库</option>
              <option value="global">全局知识库</option>
            </select>
            <Input value={name} onChange={(e) => setName(e.target.value)} placeholder="文档名称（.md / .txt）" />
            <input type="file" accept=".md,.txt" onChange={(e) => { const f = e.target.files?.[0]; if (f) readFile(f) }} />
          </div>
          <Input.TextArea rows={12} value={content} onChange={(e) => setContent(e.target.value)} placeholder="粘贴 Markdown/文本内容，或选择本地 .md/.txt 文件" />
          <label style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            <input type="checkbox" checked={overwrite} onChange={(e) => setOverwrite(e.target.checked)} />
            <span className="muted">允许覆盖同名文档</span>
          </label>
        </div>
      </Modal>
    </div>
  )
}

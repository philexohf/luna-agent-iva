import { useEffect, useState } from 'react'
import { Input, Modal, Popconfirm, Tag, message } from 'antd'
import { endpoints } from '../api/endpoints'
import type { Project } from '../api/types'
import { resetActiveChat } from '../hooks/useChatStream'
import { useChatStore } from '../store/chat'

interface Props {
  projects: Project[]
  currentProjectId: string | null
  project: Project | null
  memory: string
  files: Array<{ path: string; size: number; readable: boolean }>
  onRefresh: () => void
  onGoCapture?: () => void
  onUnauthorized: () => void
}

export function ProjectPanel({ projects, currentProjectId, project, memory, files, onRefresh, onGoCapture, onUnauthorized }: Props) {
  const [createOpen, setCreateOpen] = useState(false)
  const [newName, setNewName] = useState('')
  const [newSpec, setNewSpec] = useState(JSON.stringify({
    workpiece: '',
    defect_types: [],
    judgement: {},
    sample_stats: {},
    cycle_time_ms: 300,
    camera: {},
    delivery: '',
    environment: {},
    decision_deadline: '',
  }, null, 2))
  const [requirements, setRequirements] = useState<{
    complete: boolean
    missing_required: string[]
    latest_decision_time: string
    deadline_hint: string
    table: string
  } | null>(null)
  const [editOpen, setEditOpen] = useState(false)
  const [editSpec, setEditSpec] = useState('{}')
  const [memOpen, setMemOpen] = useState(false)
  const [memSection, setMemSection] = useState('已验证结论')
  const [memText, setMemText] = useState('')
  const [filePreview, setFilePreview] = useState<{
    path: string
    name: string
    url: string
    kind: 'image' | 'pdf' | 'text'
    content?: string
    truncated?: boolean
  } | null>(null)

  const handleErr = (e: unknown) => {
    const err = e as Error & { status?: number }
    if (err.status === 401) onUnauthorized()
    else message.error(err.message || '操作失败')
  }

  useEffect(() => {
    setEditSpec(JSON.stringify(project?.spec || {}, null, 2))
  }, [project])

  useEffect(() => {
    if (!project) {
      setRequirements(null)
      return
    }
    void endpoints
      .requirements(project.id)
      .then(setRequirements)
      .catch((e) => handleErr(e))
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [project?.id, project?.updated_at])

  const createProject = async () => {
    if (!newName.trim()) return message.warning('请输入项目名称')
    let spec: Record<string, unknown> = {}
    try {
      spec = JSON.parse(newSpec || '{}')
    } catch {
      return message.error('spec 不是合法 JSON')
    }
    try {
      const data = await endpoints.createProject(newName.trim(), spec)
      setCreateOpen(false)
      setNewName('')
      message.success(`已创建项目 ${data.project.name}`)
      onRefresh()
      resetActiveChat()
      await endpoints.switchProject(data.project.id)
      useChatStore.getState().reset()
      onRefresh()
      const hist = await endpoints.history()
      useChatStore.getState().loadMessages(hist.messages as Array<{ role: string; content: unknown }>)
    } catch (e) {
      handleErr(e)
    }
  }

  const switchProject = async (pid: string) => {
    try {
      resetActiveChat()
      await endpoints.switchProject(pid)
      useChatStore.getState().reset()
      onRefresh()
      const hist = await endpoints.history()
      useChatStore.getState().loadMessages(hist.messages as Array<{ role: string; content: unknown }>)
    } catch (e) {
      handleErr(e)
    }
  }

  const saveSpec = async () => {
    if (!project) return
    let patch: Record<string, unknown>
    try {
      patch = JSON.parse(editSpec || '{}')
    } catch {
      return message.error('spec 不是合法 JSON')
    }
    try {
      await endpoints.patchProject(project.id, patch)
      message.success('spec 已更新')
      setEditOpen(false)
      onRefresh()
    } catch (e) {
      handleErr(e)
    }
  }

  const appendMemory = async () => {
    if (!project || !memText.trim()) return message.warning('请输入记忆内容')
    try {
      await endpoints.appendMemory(project.id, memSection, memText.trim())
      setMemText('')
      setMemOpen(false)
      message.success('已写入项目记忆')
      onRefresh()
    } catch (e) {
      handleErr(e)
    }
  }

  const clearAllFiles = async () => {
    if (!project) return
    try {
      const data = await endpoints.clearFiles(project.id)
      message.success(`已删除 ${data.removed} 个工作区文件`)
      setFilePreview(null)
      onRefresh()
    } catch (e) {
      handleErr(e)
    }
  }

  const deleteProject = async (pid: string) => {
    try {
      await endpoints.deleteProject(pid)
      if (pid === currentProjectId) {
        resetActiveChat()
        useChatStore.getState().reset()
      }
      message.success('项目已删除')
      onRefresh()
    } catch (e) {
      handleErr(e)
    }
  }

  const openFilePreview = async (f: { path: string }) => {
    if (!project) return
    const name = f.path.split('/').pop() || f.path
    const url = endpoints.fileUrl(project.id, f.path)
    if (/\.(png|jpe?g|bmp|webp|gif)$/i.test(f.path)) {
      setFilePreview({ path: f.path, name, url, kind: 'image' })
      return
    }
    if (/\.pdf$/i.test(f.path)) {
      setFilePreview({ path: f.path, name, url, kind: 'pdf' })
      return
    }
    try {
      const data = await endpoints.extractFileText(project.id, f.path)
      setFilePreview({ path: f.path, name, url, kind: 'text', content: data.content, truncated: data.truncated })
    } catch (e) {
      handleErr(e)
    }
  }

  const deleteFile = async (rel: string) => {
    if (!project) return
    try {
      await endpoints.deleteFile(project.id, rel)
      message.success('已删除文件')
      setFilePreview(null)
      onRefresh()
    } catch (e) {
      handleErr(e)
    }
  }

  const fileGroups = new Map<string, typeof files>()
  for (const f of files) {
    const idx = f.path.lastIndexOf('/')
    const folder = idx >= 0 ? f.path.slice(0, idx) : '根目录'
    const bucket = fileGroups.get(folder)
    if (bucket) bucket.push(f)
    else fileGroups.set(folder, [f])
  }
  const folders = Array.from(fileGroups.entries()).sort(([a], [b]) => {
    if (a === '根目录') return -1
    if (b === '根目录') return 1
    return a.localeCompare(b)
  })

  return (
    <div className="sidebar-inner">
      <div className="side-actions">
        <button type="button" className="side-nav-btn primary" onClick={() => setCreateOpen(true)}>
          <span className="nav-plus">+</span> 新建项目
        </button>
      </div>

      <div className="side-section">
        <div className="side-label-row">
          <span className="side-label">项目 <span>{projects.length}</span></span>
          {project && (
            <button type="button" className="mini-btn" onClick={() => setEditOpen(true)}>编辑需求</button>
          )}
        </div>
        <div className="side-list">
          {projects.length === 0 && <div className="side-empty">暂无项目</div>}
          {projects.map((p) => (
            <div
              key={p.id}
              className={`side-item ${p.id === currentProjectId ? 'active' : ''}`}
              title={p.id}
            >
              <button type="button" className="item-main" onClick={() => void switchProject(p.id)}>
                <span className="item-dot" />
                <span className="item-name">{p.name}</span>
                {p.id === currentProjectId && <span className="item-badge">当前</span>}
              </button>
              <Popconfirm
                title="删除项目？"
                description={`将永久删除「${p.name}」及其方案、运行记录、会话与工作区文件。`}
                okText="删除"
                cancelText="取消"
                okButtonProps={{ danger: true }}
                onConfirm={() => void deleteProject(p.id)}
              >
                <button type="button" className="item-delete" title="删除项目" aria-label={`删除项目 ${p.name}`}>×</button>
              </Popconfirm>
            </div>
          ))}
        </div>
      </div>

      {project ? (
        <>
          <div className="side-section project-brief">
            <details className="side-details">
              <summary><span>项目配置</span></summary>
              <pre className="code" style={{ maxHeight: 140 }}>{JSON.stringify(project.spec || {}, null, 2)}</pre>
            </details>
            {requirements && (
              <details className="side-details">
                <summary>
                  <span>需求采集</span>
                  <Tag
                    color={requirements.complete ? 'green' : 'orange'}
                    title={requirements.complete ? '需求已齐全' : `待补：${requirements.missing_required.join('、')}`}
                    style={!requirements.complete ? { color: '#fa8c16', borderColor: 'rgba(250, 140, 22, 0.4)', background: 'rgba(250, 140, 22, 0.1)' } : undefined}
                  >
                    {requirements.complete ? '齐全' : `待补 ${requirements.missing_required.length} 项`}
                  </Tag>
                </summary>
                <div className="details-body">
                  <div className="muted">最晚决定：{requirements.latest_decision_time || '未设置'}</div>
                  {!requirements.complete && (
                    <div className="muted">缺失：{requirements.missing_required.join('、')}</div>
                  )}
                  <pre className="code" style={{ maxHeight: 180 }}>{requirements.table}</pre>
                </div>
              </details>
            )}
            <details className="side-details">
              <summary>
                <span>项目记忆</span>
                <button type="button" className="mini-btn" onClick={(e) => { e.preventDefault(); e.stopPropagation(); setMemOpen(true) }}>补充记忆</button>
              </summary>
              <pre className="code" style={{ maxHeight: 200 }}>{memory || '（空）'}</pre>
            </details>
            <div className="workspace-scope">
              <div className="workspace-header">
                <span className="workspace-title">工作区文件</span>
              </div>
              <details className="side-details" open>
                <summary>
                  <span className="workspace-project-name" title={project.name}>{project.name}</span>
                  {files.length > 0 && (
                    <span
                      className="workspace-project-actions"
                      onClick={(e) => {
                        e.preventDefault()
                        e.stopPropagation()
                      }}
                    >
                      <span className="file-meta">{files.length}</span>
                      <Popconfirm
                        title="清空工作区文件？"
                        description={`将永久删除「${project.name}」工作区内的全部 ${files.length} 个文件（含采集图片），且不可恢复。`}
                        okText="全部删除"
                        cancelText="取消"
                        okButtonProps={{ danger: true }}
                        onConfirm={() => void clearAllFiles()}
                      >
                        <button type="button" className="mini-btn danger">
                          全部删除
                        </button>
                      </Popconfirm>
                    </span>
                  )}
                </summary>
                <div className="side-files">
                {files.length === 0 && (
                  <div className="side-empty workspace-empty">
                    <span>工作区为空</span>
                    {onGoCapture && (
                      <button type="button" className="mini-btn" onClick={onGoCapture}>
                        去采集
                      </button>
                    )}
                  </div>
                )}
                {folders.map(([folder, items]) => (
                  <details key={folder} className="side-folder" open>
                    <summary>
                      <span className="folder-name" title={folder}>{folder}</span>
                      <span className="file-meta">{items.length}</span>
                    </summary>
                    {items.map((f) => {
                      const base = f.path.split('/').pop() || f.path
                      const previewUrl = endpoints.fileUrl(project.id, f.path)
                      const isImage = /\.(png|jpe?g|bmp|webp|gif)$/i.test(f.path)
                      return (
                        <div key={f.path} className="side-file" onClick={() => void openFilePreview(f)} title={f.path}>
                          {isImage ? (
                            <img className="side-file-thumb" src={previewUrl} alt="" loading="lazy" />
                          ) : (
                            <span className="side-file-thumb placeholder">F</span>
                          )}
                          <span className="file-name">{base}</span>
                          <span className="file-meta">{Math.round(f.size / 1024)}KB</span>
                          {f.readable && (
                            <span onClick={(e) => e.stopPropagation()}>
                              <Popconfirm
                                title="删除该文件？"
                                description={f.path}
                                okText="删除"
                                cancelText="取消"
                                onConfirm={() => void deleteFile(f.path)}
                              >
                                <button type="button" className="mini-btn danger">删除</button>
                              </Popconfirm>
                            </span>
                          )}
                        </div>
                      )
                    })}
                  </details>
                ))}
                </div>
              </details>
            </div>
          </div>
        </>
      ) : (
        <div className="side-empty" style={{ padding: '8px 4px' }}>请选择或创建项目</div>
      )}

      <Modal open={createOpen} title="新建项目" onOk={() => void createProject()} onCancel={() => setCreateOpen(false)}>
        <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
          <Input placeholder="项目名称" value={newName} onChange={(e) => setNewName(e.target.value)} />
          <Input.TextArea rows={10} value={newSpec} onChange={(e) => setNewSpec(e.target.value)} placeholder="项目 spec JSON（可先填已知项，缺失项由需求采集表标出）" />
        </div>
      </Modal>

      <Modal open={editOpen} title="编辑项目" onOk={() => void saveSpec()} onCancel={() => setEditOpen(false)} width={600}>
        <Input.TextArea rows={10} value={editSpec} onChange={(e) => setEditSpec(e.target.value)} />
      </Modal>

      <Modal open={memOpen} title="补充项目记忆" onOk={() => void appendMemory()} onCancel={() => setMemOpen(false)}>
        <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
          <select
            value={memSection}
            onChange={(e) => setMemSection(e.target.value)}
            style={{ padding: 6, background: '#11151f', color: '#e6e9f0', border: '1px solid #2a3142', borderRadius: 6 }}
          >
            {['项目目标', '关键参数（已验证）', '已验证结论', '未验证推测', '失败尝试与原因', '未决项'].map((s) => (
              <option key={s} value={s}>
                {s}
              </option>
            ))}
          </select>
          <Input.TextArea rows={4} value={memText} onChange={(e) => setMemText(e.target.value)} placeholder="内容（未验证请标注 [未验证]）" />
        </div>
      </Modal>

      <Modal
        open={!!filePreview}
        title={filePreview ? `预览 · ${filePreview.name}` : '预览'}
        footer={null}
        onCancel={() => setFilePreview(null)}
        width={820}
      >
        {filePreview?.kind === 'image' && (
          <img src={filePreview.url} alt={filePreview.name} style={{ maxWidth: '100%', borderRadius: 6 }} />
        )}
        {filePreview?.kind === 'pdf' && (
          <iframe
            title={filePreview.name}
            src={filePreview.url}
            style={{ width: '100%', height: '68vh', border: 'none', borderRadius: 6, background: '#fff' }}
          />
        )}
        {filePreview?.kind === 'text' && (
          <>
            <pre className="code" style={{ maxHeight: '68vh', overflow: 'auto', whiteSpace: 'pre-wrap' }}>
              {filePreview.content || '（空）'}
            </pre>
            {filePreview.truncated && <div className="muted" style={{ marginTop: 6 }}>内容较长，仅显示前 60000 字符。</div>}
          </>
        )}
      </Modal>
    </div>
  )
}

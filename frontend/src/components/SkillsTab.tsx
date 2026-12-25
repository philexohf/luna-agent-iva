import { useCallback, useEffect, useState } from 'react'
import { Button, Input, Modal, Popconfirm, Tag, message } from 'antd'
import { endpoints } from '../api/endpoints'

interface Props {
  projectId: string | null
  refreshTick: number
  onRefresh: () => void
  onUnauthorized: () => void
}

type SkillScope = 'builtin' | 'global' | 'project'

interface SkillItem {
  name: string
  description: string
  scope: SkillScope
  file: string
  size: number
  modified: string
  readonly: boolean
}

const SCOPE_LABEL: Record<string, string> = {
  builtin: '内置',
  global: '全局',
  project: '项目',
}

const SCOPE_COLOR: Record<string, string> = {
  builtin: 'gold',
  global: 'blue',
  project: 'green',
}

export function SkillsTab({ projectId, refreshTick, onRefresh, onUnauthorized }: Props) {
  const [summary, setSummary] = useState<{
    builtin_count: number
    global_count: number
    project_count: number
    skills: SkillItem[]
  }>({ builtin_count: 0, global_count: 0, project_count: 0, skills: [] })
  const [view, setView] = useState<{ name: string; description: string; scope: string; content: string } | null>(null)
  const [addOpen, setAddOpen] = useState(false)
  const [name, setName] = useState('')
  const [description, setDescription] = useState('')
  const [scope, setScope] = useState<'project' | 'global'>(projectId ? 'project' : 'global')
  const [content, setContent] = useState('')
  const [overwrite, setOverwrite] = useState(false)
  const [busy, setBusy] = useState(false)

  const handleErr = useCallback(
    (e: unknown) => {
      const err = e as Error & { status?: number }
      if (err.status === 401) onUnauthorized()
      else message.error(err.message || '操作失败')
    },
    [onUnauthorized],
  )

  const load = useCallback(async () => {
    try {
      setSummary(await endpoints.skills(projectId || ''))
    } catch (e) {
      handleErr(e)
    }
  }, [projectId, handleErr])

  useEffect(() => {
    void load()
  }, [load, refreshTick])

  const openView = async (skill: SkillItem) => {
    try {
      const data = await endpoints.getSkill(skill.name, skill.scope, projectId || '')
      setView(data)
    } catch (e) {
      handleErr(e)
    }
  }

  const openEdit = async (skill: SkillItem) => {
    try {
      const data = await endpoints.getSkill(skill.name, skill.scope, projectId || '')
      setName(data.name)
      setDescription(data.description)
      setContent(data.content)
      setScope(skill.scope === 'global' ? 'global' : 'project')
      setOverwrite(true)
      setAddOpen(true)
    } catch (e) {
      handleErr(e)
    }
  }

  const openCreate = () => {
    setName('')
    setDescription('')
    setContent('')
    setScope(projectId ? 'project' : 'global')
    setOverwrite(false)
    setAddOpen(true)
  }

  const saveSkill = async () => {
    if (!name.trim() || !content.trim()) return message.warning('请填写技能名称和内容')
    if (scope === 'project' && !projectId) return message.warning('请先打开项目，或选择全局技能')
    setBusy(true)
    try {
      const data = await endpoints.addSkill({
        name: name.trim(),
        description: description.trim(),
        content,
        scope,
        project_id: scope === 'project' ? projectId || undefined : undefined,
        overwrite,
      })
      message.success(`已保存技能：${data.name}`)
      setAddOpen(false)
      await load()
      onRefresh()
    } catch (e) {
      handleErr(e)
    } finally {
      setBusy(false)
    }
  }

  const removeSkill = async (skill: SkillItem) => {
    try {
      await endpoints.deleteSkill(skill.scope, skill.name, projectId || '')
      message.success('已删除技能')
      await load()
    } catch (e) {
      handleErr(e)
    }
  }

  return (
    <div>
      <div className="panel-head">
        <h2 style={{ margin: 0 }}>技能</h2>
        <Button size="small" type="primary" onClick={openCreate}>新增技能</Button>
      </div>

      <div className="stat-row">
        <div className="stat"><b>{summary.builtin_count}</b>内置技能</div>
        <div className="stat"><b>{summary.global_count}</b>全局技能</div>
        <div className="stat"><b>{summary.project_count}</b>项目技能</div>
      </div>

      <div className="muted" style={{ marginBottom: 10 }}>
        技能是可复用的操作规范（SOP）：知识库负责查资料，MCP 负责接外部工具，技能告诉智能体按什么步骤做。
      </div>

      <div className="sol-list">
        {summary.skills.map((s) => (
          <div key={`${s.scope}_${s.file}`} className="sol-item" style={{ cursor: 'default', alignItems: 'center' }}>
            <span style={{ overflow: 'hidden', textOverflow: 'ellipsis', minWidth: 0 }}>
              <Tag color={SCOPE_COLOR[s.scope] || 'default'}>{SCOPE_LABEL[s.scope] || s.scope}</Tag>
              <b style={{ fontSize: 12 }}>{s.name}</b>
              {s.description && <span className="muted"> · {s.description}</span>}
            </span>
            <span style={{ display: 'flex', gap: 4, flex: '0 0 auto' }}>
              <Button size="small" onClick={() => void openView(s)}>查看</Button>
              {!s.readonly && (
                <>
                  <Button size="small" onClick={() => void openEdit(s)}>编辑</Button>
                  <Popconfirm title={`删除技能 ${s.name}？`} okText="删除" cancelText="取消" onConfirm={() => void removeSkill(s)}>
                    <Button size="small" danger>删除</Button>
                  </Popconfirm>
                </>
              )}
            </span>
          </div>
        ))}
        {summary.skills.length === 0 && <div className="muted">暂无技能</div>}
      </div>

      <Modal
        open={!!view}
        title={view ? `${SCOPE_LABEL[view.scope] || view.scope}技能 · ${view.name}` : '技能详情'}
        footer={null}
        onCancel={() => setView(null)}
        width={760}
      >
        {view?.description && <div className="muted" style={{ marginBottom: 8 }}>{view.description}</div>}
        <pre className="code" style={{ maxHeight: '60vh', overflow: 'auto' }}>{view?.content || ''}</pre>
      </Modal>

      <Modal
        open={addOpen}
        title={overwrite ? '编辑技能' : '新增技能'}
        okText="保存"
        confirmLoading={busy}
        onOk={() => void saveSkill()}
        onCancel={() => setAddOpen(false)}
        width={720}
      >
        <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
          <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
            <select
              value={scope}
              onChange={(e) => setScope(e.target.value as 'project' | 'global')}
              style={{ padding: 6, background: '#111214', color: '#e6e9f0', border: '1px solid #2c3037', borderRadius: 6 }}
            >
              <option value="project" disabled={!projectId}>项目技能</option>
              <option value="global">全局技能</option>
            </select>
            <Input value={name} onChange={(e) => setName(e.target.value)} placeholder="技能名称，如：来料抽检流程" />
          </div>
          <Input value={description} onChange={(e) => setDescription(e.target.value)} placeholder="一句话说明适用场景（可选）" />
          <Input.TextArea
            rows={14}
            value={content}
            onChange={(e) => setContent(e.target.value)}
            placeholder={'技能正文（Markdown），可包含适用场景、执行步骤、注意事项。\n无需手写 frontmatter，保存时会自动补充名称与描述。'}
          />
          <label style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            <input type="checkbox" checked={overwrite} onChange={(e) => setOverwrite(e.target.checked)} />
            <span className="muted">允许覆盖同名技能</span>
          </label>
        </div>
      </Modal>
    </div>
  )
}

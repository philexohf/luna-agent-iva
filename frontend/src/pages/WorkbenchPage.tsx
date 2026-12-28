import { useCallback, useEffect, useRef, useState } from 'react'
import { Button, Input, Modal, Tabs, message } from 'antd'
import { ApartmentOutlined } from '@ant-design/icons'
import { endpoints } from '../api/endpoints'
import { stateColor } from '../lib/agentState'
import { ApiError, getToken, setToken } from '../api/client'
import type { InfoResponse, Project, Solution } from '../api/types'
import { useChatStore, type ChatDraftHandle } from '../store/chat'
import { resetActiveChat } from '../hooks/useChatStream'
import { ReviewContext, type ReviewComposer } from '../lib/reviewDraft'
import { ChatPanel } from '../components/ChatPanel'
import { ProjectPanel } from '../components/ProjectPanel'
import { SolutionsTab } from '../components/SolutionsTab'
import { AttachmentsTab } from '../components/AttachmentsTab'
import { DevicesTab } from '../components/DevicesTab'
import { RunsTab } from '../components/RunsTab'
import { McpTab } from '../components/McpTab'
import { KnowledgeTab } from '../components/KnowledgeTab'
import { SkillsTab } from '../components/SkillsTab'
import { FeedbackTab } from '../components/FeedbackTab'
import { DiagnosticsTab } from '../components/DiagnosticsTab'
import { DeploymentTab } from '../components/DeploymentTab'
import { ModelsTab } from '../components/ModelsTab'
import { SettingsPanel } from '../components/SettingsPanel'
import { SessionsModal } from '../components/SessionsModal'
import { AuditTab } from '../components/AuditTab'

export function WorkbenchPage() {
  const reviewComposer = useRef<ReviewComposer>(null)
  const chatDraftRef = useRef<ChatDraftHandle>(null)
  const [info, setInfo] = useState<InfoResponse | null>(null)
  const [projects, setProjects] = useState<Project[]>([])
  const [currentProjectId, setCurrentProjectId] = useState<string | null>(null)
  const [project, setProject] = useState<Project | null>(null)
  const [memory, setMemory] = useState('')
  const [files, setFiles] = useState<Array<{ path: string; size: number; readable: boolean }>>([])
  const [solutions, setSolutions] = useState<Solution[]>([])
  const [refreshTick, setRefreshTick] = useState(0)
  const [needsLogin, setNeedsLogin] = useState(false)
  const [loginUser, setLoginUser] = useState('default')
  const [loginPass, setLoginPass] = useState('')
  const [loginBusy, setLoginBusy] = useState(false)
  const [settingsOpen, setSettingsOpen] = useState(false)
  const [sessionsOpen, setSessionsOpen] = useState(false)
  const [panelTab, setPanelTab] = useState('solutions')
  const [knowledgeOpen, setKnowledgeOpen] = useState(false)
  const [skillsOpen, setSkillsOpen] = useState(false)
  const [mcpOpen, setMcpOpen] = useState(false)
  const [rightOpen, setRightOpen] = useState(true)
  const [agentState, setAgentState] = useState('idle')
  const refreshSeq = useRef(0)
  const projectLoadSeq = useRef(0)
  const loadedPidRef = useRef<string | null>(null)

  const handleErr = useCallback((e: unknown) => {
    if (e instanceof ApiError && e.status === 401) {
      setNeedsLogin(true)
      return
    }
    message.error((e as Error).message || '加载失败')
  }, [])

  const loadProjectScoped = useCallback(async (pid: string | null) => {
    const seq = ++projectLoadSeq.current
    if (!pid) {
      loadedPidRef.current = null
      setProject(null)
      setMemory('')
      setFiles([])
      setSolutions([])
      return
    }
    if (loadedPidRef.current !== pid) {
      loadedPidRef.current = pid
      setProject(null)
      setMemory('')
      setFiles([])
      setSolutions([])
    }
    try {
      const [proj, fileData, solData] = await Promise.all([
        endpoints.project(pid),
        endpoints.files(pid),
        endpoints.solutions(pid),
      ])
      if (seq !== projectLoadSeq.current) return
      setProject(proj.project)
      setMemory(proj.memory)
      setFiles(fileData.files)
      setSolutions(solData.solutions)
    } catch (e) {
      if (seq === projectLoadSeq.current) handleErr(e)
    }
  }, [handleErr])

  const refreshAll = useCallback(async () => {
    const seq = ++refreshSeq.current
    try {
      const [infoData, projData] = await Promise.all([endpoints.info(), endpoints.projects()])
      if (seq !== refreshSeq.current) return
      const pid = projData.current_project_id
      if (loadedPidRef.current !== pid) {
        resetActiveChat()
        setSessionsOpen(false)
      }
      setInfo(infoData)
      setAgentState(infoData.state || 'idle')
      setProjects(projData.projects)
      setCurrentProjectId(pid)
      await loadProjectScoped(pid)
      if (seq === refreshSeq.current) setRefreshTick((n) => n + 1)
    } catch (e) {
      if (seq === refreshSeq.current) handleErr(e)
    }
  }, [handleErr, loadProjectScoped])

  useEffect(() => {
    let active = true
    const pollState = async () => {
      if (document.hidden) return
      try {
        const data = await endpoints.state()
        if (active) setAgentState(data.current || 'idle')
      } catch {
        /* 状态轮询失败不打断界面 */
      }
    }
    void pollState()
    const timer = window.setInterval(() => void pollState(), 3000)
    const onVisibility = () => {
      if (!document.hidden) void pollState()
    }
    document.addEventListener('visibilitychange', onVisibility)
    return () => {
      active = false
      window.clearInterval(timer)
      document.removeEventListener('visibilitychange', onVisibility)
    }
  }, [])

  useEffect(() => {
    void refreshAll()
  }, [refreshAll])

  useEffect(() => {
    if (!info?.user_id) return
    let active = true
    void endpoints.history().then((data) => {
      const store = useChatStore.getState()
      if (active && data.current_project_id === currentProjectId && !store.busy && !store.entries.length) {
        store.loadMessages(data.messages as Array<{ role: string; content: unknown }>)
      }
    }).catch((error) => {
      if (active) handleErr(error)
    })
    return () => { active = false }
  }, [info?.user_id, currentProjectId, handleErr])

  const doLogin = async () => {
    if (!loginPass.trim()) return message.warning('请输入密码')
    setLoginBusy(true)
    try {
      const data = await endpoints.login(loginUser.trim() || 'default', loginPass)
      resetActiveChat()
      setToken(data.token)
      setNeedsLogin(false)
      setLoginPass('')
      message.success(`已登录：${data.user_id}`)
      await refreshAll()
    } catch (e) {
      message.error((e as Error).message || '登录失败')
    } finally {
      setLoginBusy(false)
    }
  }

  const logout = async () => {
    try {
      await endpoints.logout()
    } catch {
      /* ignore */
    }
    setToken('')
    refreshSeq.current++
    resetActiveChat()
    setProjects([])
    setCurrentProjectId(null)
    await loadProjectScoped(null)
    setInfo(null)
    setNeedsLogin(true)
    message.info('已退出登录')
  }

  const onProjectRefresh = () => {
    void refreshAll()
  }

  const goCapture = () => {
    setPanelTab('devices')
    setRightOpen(true)
  }

  const clearHistory = async () => {
    try {
      await endpoints.clearHistory()
      useChatStore.getState().reset()
      message.success('对话已清空')
    } catch (e) {
      handleErr(e)
    }
  }

  const switchPhase = async (next?: 'plan' | 'execute') => {
    if (!info) return
    const target = next || (info.phase === 'plan' ? 'execute' : 'plan')
    try {
      await endpoints.setPhase(target)
      message.success(target === 'plan' ? '已切换到规划阶段' : '已切换到执行阶段')
      await refreshAll()
    } catch (e) {
      message.error((e as Error).message || '切换阶段失败')
    }
  }

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="sidebar-brand">
          <img src="/luna-logo.webp" className="brand-mark-img" alt="露娜" />
          <div>
            <div className="brand-title">露娜工业智能体</div>
            <div className="brand-sub">LUNA INDUSTRIAL VISION AGENT</div>
          </div>
        </div>
        <ProjectPanel
          projects={projects}
          currentProjectId={currentProjectId}
          project={project}
          memory={memory}
          files={files}
          onRefresh={onProjectRefresh}
          onGoCapture={goCapture}
          onUnauthorized={() => setNeedsLogin(true)}
        />
        <div className="sidebar-footer">
          {info && (
            <div className="user-chip">
              <span className="avatar-dot">{String(info.user_id || 'U').slice(0, 1).toUpperCase()}</span>
              <div>
                <div className="user-name">{info.user_id}</div>
                <div className="user-role">本地工作区</div>
              </div>
            </div>
          )}
          <div className="sidebar-footer-actions">
            <Button size="small" onClick={() => setSettingsOpen(true)}>设置</Button>
            {getToken() ? <Button size="small" onClick={() => void logout()}>退出</Button> : null}
          </div>
        </div>
      </aside>

      <section className="main-area">
        <header className="topbar">
          <div className="topbar-left" />
          <div className="topbar-right">
            <button type="button" className="ghost-btn" onClick={() => setKnowledgeOpen(true)}>知识库</button>
            <button type="button" className="ghost-btn" onClick={() => setSkillsOpen(true)}>技能</button>
            <button type="button" className="ghost-btn" onClick={() => setMcpOpen(true)}>MCP</button>
            <span
              className="state-symbol"
              style={{ color: stateColor(agentState) }}
              title={`任务状态机：${agentState}`}
              aria-label={`任务状态机：${agentState}`}
            >
              <ApartmentOutlined />
            </span>
            <button
              type="button"
              className="ghost-btn"
              title="同步后端状态（项目 / 文件 / 任务）"
              onClick={() => void refreshAll()}
            >
              刷新
            </button>
            <button
              type="button"
              className={`ghost-btn icon-btn ${rightOpen ? 'active' : ''}`}
              title={rightOpen ? '收起工作台' : '展开工作台'}
              aria-label={rightOpen ? '收起工作台' : '展开工作台'}
              onClick={() => setRightOpen((v) => !v)}
            >
              {rightOpen ? '»' : '«'}
            </button>
          </div>
        </header>
        <div className="main-content">
          <ChatPanel
            reviewComposer={reviewComposer}
            draftRef={chatDraftRef}
            key={JSON.stringify([info?.user_id, currentProjectId])}
            projectId={currentProjectId}
            model={info?.model}
            multimodal={info?.multimodal}
            phase={info?.phase}
            onPhaseChange={(p) => void switchPhase(p)}
            onModelChanged={() => void refreshAll()}
            onOpenSettings={() => setSettingsOpen(true)}
            onOpenSessions={currentProjectId ? () => setSessionsOpen(true) : undefined}
            onClearHistory={() => void clearHistory()}
            onRefresh={onProjectRefresh}
            onUnauthorized={() => setNeedsLogin(true)}
          />
        </div>
      </section>

      {rightOpen && (
      <aside className="right-panel">
        <div className="right-panel-head">
          <span className="panel-label">工作台</span>
        </div>
          {info ? (
            <Tabs
              size="small"
              activeKey={panelTab}
              onChange={setPanelTab}
              items={[
                {
                  key: 'solutions',
                  label: '方案预览',
                  children: (
                    <ReviewContext.Provider value={info.multimodal ? reviewComposer : null}>
                      <SolutionsTab
                        projectId={currentProjectId}
                        models={info.models || []}
                        refreshTick={refreshTick}
                        onRefresh={onProjectRefresh}
                        onUnauthorized={() => setNeedsLogin(true)}
                      />
                    </ReviewContext.Provider>
                  ),
                },
                {
                  key: 'attachments',
                  label: '附件',
                  children: (
                    <AttachmentsTab
                      projectId={currentProjectId}
                      refreshTick={refreshTick}
                      onRefresh={onProjectRefresh}
                      onUnauthorized={() => setNeedsLogin(true)}
                      onReference={(att) => chatDraftRef.current?.addAttachment(att) ?? false}
                    />
                  ),
                },
                {
                  key: 'devices',
                  label: '采集设备',
                  children: (
                    <DevicesTab
                      projectId={currentProjectId}
                      models={info.models || []}
                      solutions={solutions}
                      refreshTick={refreshTick}
                      onRefresh={onProjectRefresh}
                      onUnauthorized={() => setNeedsLogin(true)}
                    />
                  ),
                },
                {
                  key: 'runs',
                  label: '运行任务',
                  children: (
                    <RunsTab
                      projectId={currentProjectId}
                      refreshTick={refreshTick}
                      onUnauthorized={() => setNeedsLogin(true)}
                    />
                  ),
                },
                {
                  key: 'feedback',
                  label: '反馈回归',
                  children: (
                    <FeedbackTab
                      projectId={currentProjectId}
                      refreshTick={refreshTick}
                      onRefresh={onProjectRefresh}
                      onUnauthorized={() => setNeedsLogin(true)}
                    />
                  ),
                },
                {
                  key: 'diagnostics',
                  label: '诊断',
                  children: (
                    <DiagnosticsTab
                      projectId={currentProjectId}
                      refreshTick={refreshTick}
                      onRefresh={onProjectRefresh}
                      onUnauthorized={() => setNeedsLogin(true)}
                    />
                  ),
                },
                {
                  key: 'models',
                  label: '模型管理',
                  children: (
                    <ModelsTab
                      refreshTick={refreshTick}
                      onRefresh={onProjectRefresh}
                      onUnauthorized={() => setNeedsLogin(true)}
                    />
                  ),
                },
                {
                  key: 'deployment',
                  label: '部署验收',
                  children: (
                    <DeploymentTab
                      projectId={currentProjectId}
                      refreshTick={refreshTick}
                      onRefresh={onProjectRefresh}
                      onUnauthorized={() => setNeedsLogin(true)}
                    />
                  ),
                },
                {
                  key: 'audit',
                  label: '审计',
                  children: <AuditTab onUnauthorized={() => setNeedsLogin(true)} />,
                },
              ]}
            />
          ) : (
            <div className="muted">加载中…</div>
          )}
      </aside>
      )}

      <Modal
        open={knowledgeOpen}
        title="知识库"
        footer={null}
        onCancel={() => setKnowledgeOpen(false)}
        width={820}
      >
        <div style={{ maxHeight: '70vh', overflowY: 'auto' }}>
          <KnowledgeTab
            projectId={currentProjectId}
            refreshTick={refreshTick}
            onRefresh={onProjectRefresh}
            onUnauthorized={() => setNeedsLogin(true)}
          />
        </div>
      </Modal>

      <Modal
        open={skillsOpen}
        title="技能"
        footer={null}
        onCancel={() => setSkillsOpen(false)}
        width={820}
      >
        <div style={{ maxHeight: '70vh', overflowY: 'auto' }}>
          <SkillsTab
            projectId={currentProjectId}
            refreshTick={refreshTick}
            onRefresh={onProjectRefresh}
            onUnauthorized={() => setNeedsLogin(true)}
          />
        </div>
      </Modal>

      <Modal
        open={mcpOpen}
        title="MCP 服务器"
        footer={null}
        onCancel={() => setMcpOpen(false)}
        width={820}
      >
        <div style={{ maxHeight: '70vh', overflowY: 'auto' }}>
          <McpTab onUnauthorized={() => setNeedsLogin(true)} />
        </div>
      </Modal>

      <SettingsPanel
        open={settingsOpen}
        onClose={() => setSettingsOpen(false)}
        onSaved={() => void refreshAll()}
        onUnauthorized={() => setNeedsLogin(true)}
      />

      <SessionsModal
        open={sessionsOpen}
        projectId={currentProjectId}
        onClose={() => setSessionsOpen(false)}
        onUnauthorized={() => setNeedsLogin(true)}
      />

      <Modal
        open={needsLogin}
        title="登录露娜工业智能体"
        okText="登录"
        confirmLoading={loginBusy}
        onOk={() => void doLogin()}
        onCancel={() => setNeedsLogin(false)}
        maskClosable={false}
      >
        <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
          <label className="muted">用户名</label>
          <Input value={loginUser} onChange={(e) => setLoginUser(e.target.value)} placeholder="default / admin" />
          <label className="muted">密码</label>
          <Input.Password value={loginPass} onChange={(e) => setLoginPass(e.target.value)} onPressEnter={() => void doLogin()} />
          <div className="muted">启用认证后需登录；默认本地单机模式无需登录。</div>
        </div>
      </Modal>
    </div>
  )
}

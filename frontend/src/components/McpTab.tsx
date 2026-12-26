import { useCallback, useEffect, useState } from 'react'
import { Button, Input, Modal, Switch, Table, Tag, message } from 'antd'
import { endpoints } from '../api/endpoints'
import type { MCPServerInfo } from '../api/types'

export function McpTab({ onUnauthorized }: { onUnauthorized: () => void }) {
  const [servers, setServers] = useState<MCPServerInfo[]>([])
  const [editOpen, setEditOpen] = useState(false)
  const [form, setForm] = useState({ id: '', name: '', url: '', transport: 'streamable_http', token_ref: '', allow: '', enabled: true })
  const [testing, setTesting] = useState<string | null>(null)

  const handleErr = useCallback((e: unknown) => {
    const err = e as Error & { status?: number }
    if (err.status === 401) onUnauthorized()
    else message.error(err.message || '操作失败')
  }, [onUnauthorized])

  const load = useCallback(async () => {
    try {
      const data = await endpoints.mcpServers()
      setServers(data.servers)
    } catch (e) {
      handleErr(e)
    }
  }, [handleErr])

  useEffect(() => {
    void load()
  }, [load])

  const openEdit = (server?: MCPServerInfo) => {
    if (server) {
      setForm({
        id: server.id,
        name: server.name,
        url: server.url,
        transport: server.transport,
        token_ref: server.token_ref,
        allow: (server.allow || []).join(','),
        enabled: server.enabled,
      })
    } else {
      setForm({ id: '', name: '', url: '', transport: 'streamable_http', token_ref: '', allow: '', enabled: true })
    }
    setEditOpen(true)
  }

  const save = async () => {
    if (!form.id.trim() || !form.url.trim()) return message.warning('id 与 url 必填')
    const payload = {
      id: form.id.trim(),
      name: form.name.trim() || form.id.trim(),
      url: form.url.trim(),
      transport: form.transport,
      token_ref: form.token_ref.trim(),
      enabled: form.enabled,
      allow: form.allow.trim() ? form.allow.split(',').map((x) => x.trim()).filter(Boolean) : null,
    }
    try {
      await endpoints.saveMcpServer(payload)
      message.success('已保存 MCP 配置')
      setEditOpen(false)
      await load()
    } catch (e) {
      handleErr(e)
    }
  }

  const test = async (server: MCPServerInfo) => {
    setTesting(server.id)
    try {
      const data = await endpoints.testMcpServer(server.id)
      if (data.ok) message.success(`连接成功，发现 ${data.tool_count ?? 0} 个工具`)
      else message.error(data.error || '连接失败')
      await load()
    } catch (e) {
      handleErr(e)
    } finally {
      setTesting(null)
    }
  }

  const remove = (server: MCPServerInfo) => {
    Modal.confirm({
      title: '删除 MCP 服务器',
      content: `确认删除 ${server.name}（${server.id}）？`,
      okText: '删除',
      cancelText: '取消',
      okButtonProps: { danger: true },
      onOk: async () => {
        try {
          await endpoints.deleteMcpServer(server.id)
          message.success('已删除')
          await load()
        } catch (e) {
          handleErr(e)
        }
      },
    })
  }

  return (
    <div>
      <div className="panel-head">
        <h2 style={{ margin: 0 }}>MCP 服务器</h2>
        <div style={{ display: 'flex', gap: 6 }}>
          {!servers.some((s) => s.id === 'luna_search') && (
            <Button size="small" onClick={() => {
              setForm({
                id: 'luna_search', name: 'luna_search', url: 'http://127.0.0.1:8765/mcp',
                transport: 'streamable_http', token_ref: '', allow: 'web_search,web_read', enabled: true,
              })
              setEditOpen(true)
            }}>添加联网搜索</Button>
          )}
          <Button size="small" type="primary" onClick={() => openEdit()}>添加</Button>
        </div>
      </div>
      <Table
        size="small"
        pagination={false}
        rowKey="id"
        dataSource={servers}
        locale={{ emptyText: '暂无 MCP 配置' }}
        columns={[
          { title: 'ID', dataIndex: 'id', width: 100, ellipsis: true },
          { title: '地址', dataIndex: 'url', ellipsis: true },
          { title: '传输', dataIndex: 'transport', width: 110 },
          {
            title: '状态',
            width: 80,
            render: (_: unknown, s: MCPServerInfo) => (
              <Tag color={!s.enabled ? 'default' : s.available ? 'green' : 'red'}>{!s.enabled ? '停用' : s.available ? '在线' : '离线'}</Tag>
            ),
          },
          {
            title: '操作',
            width: 160,
            render: (_: unknown, s: MCPServerInfo) => (
              <span style={{ display: 'flex', gap: 4 }}>
                <Button size="small" loading={testing === s.id} onClick={() => void test(s)}>测试</Button>
                <Button size="small" onClick={() => openEdit(s)}>编辑</Button>
                <Button size="small" danger onClick={() => remove(s)}>删除</Button>
              </span>
            ),
          },
        ]}
      />
      <div className="muted" style={{ marginTop: 8 }}>
        token_ref 仅存引用（如 <span className="mono">env:MCP_TOKEN</span>）；未知工具默认需审批。
      </div>

      <Modal open={editOpen} title="MCP 服务器配置" onOk={() => void save()} onCancel={() => setEditOpen(false)} width={560}>
        {form.id === 'luna_search' && (
          <p>请先在 IVA 所在主机启动 luna-search-mcp/server.py。查询词和网页地址将发往 Tavily。请在搜索服务环境中配置 TAVILY_API_KEY，不要填入此表单。</p>
        )}
        <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
          <label className="muted">服务器 ID</label>
          <Input value={form.id} onChange={(e) => setForm({ ...form, id: e.target.value })} placeholder="cloud" />
          <label className="muted">名称</label>
          <Input value={form.name} onChange={(e) => setForm({ ...form, name: e.target.value })} placeholder="视觉云平台" />
          <label className="muted">URL</label>
          <Input value={form.url} onChange={(e) => setForm({ ...form, url: e.target.value })} placeholder="http://.../mcp" />
          <label className="muted">传输协议</label>
          <select
            value={form.transport}
            onChange={(e) => setForm({ ...form, transport: e.target.value })}
            style={{ padding: 6, background: '#11151f', color: '#e6e9f0', border: '1px solid #2a3142', borderRadius: 6 }}
          >
            <option value="streamable_http">streamable_http</option>
            <option value="sse">sse</option>
          </select>
          <label className="muted">token 引用</label>
          <Input value={form.token_ref} onChange={(e) => setForm({ ...form, token_ref: e.target.value })} placeholder="env:MCP_TOKEN 或 secret:cloud" />
          <label className="muted">工具白名单（逗号分隔，留空表示全部）</label>
          <Input value={form.allow} onChange={(e) => setForm({ ...form, allow: e.target.value })} placeholder="tool_a,tool_b" />
          <label style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            <Switch checked={form.enabled} onChange={(v) => setForm({ ...form, enabled: v })} />
            <span className="muted">启用</span>
          </label>
        </div>
      </Modal>
    </div>
  )
}

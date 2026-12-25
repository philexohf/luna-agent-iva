import { useCallback, useEffect, useState } from 'react'
import { Button, Table, Tag, message } from 'antd'
import { endpoints } from '../api/endpoints'
import type { AuditItem } from '../api/types'

export function AuditTab({ onUnauthorized }: { onUnauthorized: () => void }) {
  const [items, setItems] = useState<AuditItem[]>([])
  const [usage, setUsage] = useState<Record<string, unknown>>({})
  const [days, setDays] = useState(7)

  const handleErr = useCallback((e: unknown) => {
    const err = e as Error & { status?: number }
    if (err.status === 401) onUnauthorized()
    else message.error(err.message || '操作失败')
  }, [onUnauthorized])

  const load = useCallback(async () => {
    try {
      const [audit, u] = await Promise.all([endpoints.audit(days, 150), endpoints.usage(days)])
      setItems(audit.items)
      setUsage(u.summary || {})
    } catch (e) {
      handleErr(e)
    }
  }, [days, handleErr])

  useEffect(() => {
    void load()
  }, [load])

  return (
    <div>
      <div className="panel-head">
        <h2 style={{ margin: 0 }}>审计</h2>
        <div style={{ display: 'flex', gap: 6 }}>
          <select
            value={days}
            onChange={(e) => setDays(parseInt(e.target.value, 10))}
            style={{ padding: 4, background: '#11151f', color: '#e6e9f0', border: '1px solid #2a3142', borderRadius: 6 }}
          >
            <option value={1}>1 天</option>
            <option value={7}>7 天</option>
            <option value={30}>30 天</option>
          </select>
          <Button size="small" onClick={() => void load()}>刷新</Button>
        </div>
      </div>

      <h3>用量摘要</h3>
      <pre className="code" style={{ maxHeight: 120 }}>{JSON.stringify(usage, null, 2)}</pre>

      <h3>记录（{items.length}）</h3>
      <Table
        size="small"
        pagination={{ pageSize: 10, hideOnSinglePage: true }}
        rowKey={(_, index) => String(index)}
        dataSource={items}
        columns={[
          { title: '时间', dataIndex: 'ts', width: 140 },
          { title: '事件', dataIndex: 'event_type', width: 110 },
          { title: '目标', dataIndex: 'target', ellipsis: true },
          {
            title: '结果',
            dataIndex: 'outcome',
            width: 80,
            render: (v: string) => <Tag color={v === 'ok' ? 'green' : v === 'failed' ? 'red' : 'orange'}>{v}</Tag>,
          },
          {
            title: '详情',
            dataIndex: 'detail',
            ellipsis: true,
            render: (v: unknown) => (typeof v === 'string' ? v : JSON.stringify(v)),
          },
        ]}
      />
    </div>
  )
}

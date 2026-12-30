import { useCallback, useEffect, useState } from 'react'
import { Table, Tag, message } from 'antd'
import { endpoints } from '../api/endpoints'
import type { AuditItem, BudgetSnapshot, UsageToday } from '../api/types'

const limitText = (limit: number, unit = '') => (limit > 0 ? `${limit}${unit}` : '不限制')

export function AuditTab({ onUnauthorized }: { onUnauthorized: () => void }) {
  const [items, setItems] = useState<AuditItem[]>([])
  const [usage, setUsage] = useState<Record<string, unknown>>({})
  const [budget, setBudget] = useState<BudgetSnapshot | null>(null)
  const [today, setToday] = useState<UsageToday>({})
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
      setBudget(u.budget || null)
      setToday(u.today || {})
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
        </div>
      </div>

      <h3>资源预算</h3>
      {budget ? (
        <div className="card" style={{ marginBottom: 10, fontSize: 12 }}>
          <div className="kv">
            <span className="k">模型请求</span>
            <span>{budget.used.requests} / {limitText(budget.limits.max_requests, ' 次')}</span>
            <span className="k">Token</span>
            <span>{budget.used.total_tokens} / {limitText(budget.limits.max_tokens)}</span>
            <span className="k">工具调用</span>
            <span>{budget.used.tool_calls} / {limitText(budget.limits.max_tool_calls, ' 次')}</span>
            <span className="k">本次时长</span>
            <span>{budget.used.elapsed_seconds}s / {limitText(budget.limits.max_seconds, 's')}</span>
            <span className="k">估算费用</span>
            <span>{budget.used.estimated_cost} / {limitText(budget.limits.max_cost)}</span>
            {budget.stop_reason && (
              <>
                <span className="k">停止原因</span>
                <span style={{ color: '#f39c12' }}>{budget.stop_reason}</span>
              </>
            )}
          </div>
        </div>
      ) : <div className="muted">暂无预算数据</div>}

      <h3>今日用量</h3>
      <div className="card" style={{ marginBottom: 10, fontSize: 12 }}>
        请求 {today.total_requests ?? 0} 次 · 总 Token {today.total_tokens ?? 0}（输入 {today.prompt_tokens ?? 0} / 输出 {today.completion_tokens ?? 0}）
      </div>

      <h3>周期用量摘要</h3>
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

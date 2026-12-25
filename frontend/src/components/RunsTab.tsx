import { useCallback, useEffect, useState } from 'react'
import { Button, Image, Modal, Progress, Table, Tag, message } from 'antd'
import { endpoints } from '../api/endpoints'
import type { Job, RunRecord } from '../api/types'

interface Props {
  projectId: string | null
  refreshTick: number
  onRefresh: () => void
  onUnauthorized: () => void
}

const jobColor: Record<string, string> = { queued: 'default', running: 'blue', succeeded: 'green', failed: 'red', cancelled: 'orange' }

export function RunsTab({ projectId, refreshTick, onRefresh, onUnauthorized }: Props) {
  const [runs, setRuns] = useState<RunRecord[]>([])
  const [jobs, setJobs] = useState<Job[]>([])
  const [detail, setDetail] = useState<RunRecord | null>(null)

  const handleErr = useCallback((e: unknown) => {
    const err = e as Error & { status?: number }
    if (err.status === 401) onUnauthorized()
    else message.error(err.message || '操作失败')
  }, [onUnauthorized])

  const loadRuns = useCallback(async () => {
    if (!projectId) {
      setRuns([])
      return
    }
    try {
      const data = await endpoints.runs(projectId, 30)
      setRuns(data.runs)
    } catch (e) {
      handleErr(e)
    }
  }, [projectId, handleErr])

  const loadJobs = useCallback(async () => {
    try {
      const data = await endpoints.jobs(30)
      setJobs(data.jobs)
    } catch (e) {
      handleErr(e)
    }
  }, [handleErr])

  useEffect(() => {
    void loadRuns()
    void loadJobs()
  }, [loadRuns, loadJobs, refreshTick])

  useEffect(() => {
    const timer = setInterval(() => {
      void loadJobs()
    }, 4000)
    return () => clearInterval(timer)
  }, [loadJobs])

  const cancelJob = async (job: Job) => {
    try {
      await endpoints.cancelJob(job.id)
      message.success('已请求取消任务')
      await loadJobs()
    } catch (e) {
      handleErr(e)
    }
  }

  return (
    <div>
      <div className="panel-head">
        <h2 style={{ margin: 0 }}>运行与任务</h2>
        <Button size="small" onClick={() => { void loadRuns(); void loadJobs(); onRefresh() }}>刷新</Button>
      </div>

      <h3>后台任务（{jobs.length}）</h3>
      <div className="sol-list">
        {jobs.length === 0 && <div className="muted">暂无后台任务</div>}
        {jobs.slice(0, 10).map((j) => (
          <div key={j.id} className="sol-item" style={{ cursor: 'default', alignItems: 'center' }}>
            <div style={{ flex: 1, minWidth: 0 }}>
              <div className="mono" style={{ fontSize: 11, overflow: 'hidden', textOverflow: 'ellipsis' }}>{j.id} · {j.kind}</div>
              <div style={{ marginTop: 3 }}>
                <Tag color={jobColor[j.status] || 'default'}>{j.status}</Tag>
                {j.status === 'running' && <Progress percent={Math.round((j.progress || 0) * 100)} size="small" style={{ width: 120, display: 'inline-block', marginLeft: 4 }} />}
                {j.error && <span className="muted">{j.error}</span>}
              </div>
            </div>
            {(j.status === 'queued' || j.status === 'running') && (
              <Button size="small" danger onClick={() => void cancelJob(j)}>取消</Button>
            )}
          </div>
        ))}
      </div>

      <h3>执行记录（{runs.length}）</h3>
      <Table
        size="small"
        pagination={{ pageSize: 8, hideOnSinglePage: true }}
        rowKey="id"
        dataSource={runs}
        onRow={(r) => ({ onClick: () => setDetail(r), style: { cursor: 'pointer' } })}
        columns={[
          { title: 'run_id', dataIndex: 'id', ellipsis: true },
          {
            title: '状态',
            dataIndex: 'status',
            width: 90,
            render: (v: string) => <Tag color={v === 'succeeded' ? 'green' : v === 'failed' ? 'red' : 'default'}>{v}</Tag>,
          },
          {
            title: 'NG / 总数',
            width: 90,
            render: (_: unknown, r: RunRecord) => `${(r.metrics?.ng as number) ?? '?'}/${(r.metrics?.total as number) ?? '?'}`,
          },
          { title: '模型', dataIndex: 'model_id', ellipsis: true },
        ]}
      />

      <Modal open={!!detail} title={`执行记录 ${detail?.id || ''}`} footer={null} onCancel={() => setDetail(null)} width={760}>
        {detail && (
          <div>
            <div className="kv" style={{ marginBottom: 10 }}>
              <span className="k">状态</span><span>{detail.status}</span>
              <span className="k">指标</span><span className="mono">{JSON.stringify(detail.metrics)}</span>
              <span className="k">模型 / 哈希</span><span className="mono">{detail.model_id} · {detail.model_hash.slice(0, 12)}…</span>
              <span className="k">输入哈希</span><span className="mono">{detail.input_hash.slice(0, 16)}…</span>
              <span className="k">绑定方案</span><span>{detail.solution_id ? `${detail.solution_id} v${detail.solution_version}` : '—'}</span>
              <span className="k">spec_hash</span><span className="mono">{detail.spec_hash}</span>
              {detail.error && (<><span className="k">错误</span><span style={{ color: '#f87171' }}>{detail.error}</span></>)}
            </div>
            <Table
              size="small"
              pagination={false}
              rowKey="file"
              dataSource={detail.results}
              columns={[
                { title: '文件', dataIndex: 'file', ellipsis: true },
                { title: '判定', dataIndex: 'verdict', width: 70, render: (v: string) => <Tag color={v === 'NG' ? 'red' : 'green'}>{v}</Tag> },
                { title: '分数', dataIndex: 'score', width: 70 },
                { title: '缺陷数', width: 70, render: (_: unknown, r: RunRecord['results'][number]) => (r.defects || []).length },
              ]}
            />
            {projectId && detail.results.length > 0 && (
              <div className="thumb-grid" style={{ marginTop: 10 }}>
                <Image.PreviewGroup>
                  {detail.results.slice(0, 12).map((r) => (
                    <div key={r.file} className="thumb-card">
                      <Image src={endpoints.fileUrl(projectId, r.file)} height={110} style={{ objectFit: 'cover' }} />
                      <div className="cap">{r.file.split('/').pop()}</div>
                    </div>
                  ))}
                </Image.PreviewGroup>
              </div>
            )}
          </div>
        )}
      </Modal>
    </div>
  )
}

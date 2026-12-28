import { useEffect, useRef, useState } from 'react'
import { Button, Progress, message } from 'antd'
import { ApiError } from '../api/client'
import { endpoints } from '../api/endpoints'
import type { Job } from '../api/types'

type Props = {
  initial: Job
  label: string
  onError: (error: unknown) => void
  onFinish: () => void
}

export function JobProgress({ initial, label, onError, onFinish }: Props) {
  const [job, setJob] = useState(initial)
  const [retrying, setRetrying] = useState(false)
  const [sending, setSending] = useState(false)
  const callbacks = useRef({ onError, onFinish })
  callbacks.current = { onError, onFinish }

  useEffect(() => {
    let active = true
    let timer: ReturnType<typeof setTimeout>
    let failures = 0

    async function poll() {
      try {
        const { job: next } = await endpoints.experimentJob(initial.id)
        if (!active) return
        failures = 0
        setRetrying(false)
        setJob(next)
        if (next.status === 'queued' || next.status === 'running') {
          timer = setTimeout(poll, 1200)
          return
        }
        if (next.status === 'succeeded') message.success(label + '完成')
        else if (next.status === 'cancelled') message.info(label + '已取消')
        else message.error(next.error || label + '失败')
        callbacks.current.onFinish()
      } catch (error) {
        if (!active) return
        if (error instanceof ApiError && [401, 403, 404].includes(error.status)) {
          callbacks.current.onError(error)
          callbacks.current.onFinish()
          return
        }
        setRetrying(true)
        timer = setTimeout(poll, Math.min(15000, 1500 * 2 ** failures++))
      }
    }
    timer = setTimeout(poll, 1000)
    return () => { active = false; clearTimeout(timer) }
  }, [initial.id, label])

  async function cancel() {
    setSending(true)
    try {
      const result = await endpoints.cancelJob(job.id)
      setJob(result.job)
      if (!result.cancelled) message.info('任务已结束、已请求取消或正在保存结果，请核对最新状态')
    } catch (error) {
      onError(error)
    } finally {
      setSending(false)
    }
  }

  const active = job.status === 'running' || job.status === 'queued'
  return <div>
    <Progress percent={Math.round(job.progress * 100)} />
    <span className="mono">{job.id}</span> · {job.message || '排队中'}{' '}
    <Button size="small" loading={sending} disabled={!active || job.cancel_requested || job.finalizing}
      onClick={() => void cancel()}>取消{label}</Button>
    {retrying && <p role="status">暂时无法获取进度，正在重试。任务可能仍在运行。</p>}
  </div>
}

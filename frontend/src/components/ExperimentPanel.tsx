import { useEffect, useState } from 'react'
import { Button, Checkbox, Input, InputNumber, Modal, Select, Table, Tag, message } from 'antd'
import { endpoints } from '../api/endpoints'
import type { ReviewTarget } from '../api/inspection'
import { SampleReview } from './SampleReview'
import { Strategy } from './Strategy'
import { JobProgress } from './JobProgress'
import type { DiagnosisSample, Experience, Experiment, ExperimentReview, Job, JointResult, ReviewRoute } from '../api/types'

interface Props {
  sid: string
  version: number
  onError: (error: unknown) => void
  onApplied: () => void
}

type Trial = Experiment['rows'][number]
const percent = (n: number | null) => n === null ? '—' : (n * 100).toFixed(1) + '%'
const changes = (row: Pick<Trial, 'changes'>) => Object.entries(row.changes).map(([k, v]) => k + ' = ' + v).join('，')

const outcomes = { improved: '改善', worse: '退化', tradeoff: '一项改善、一项退化', unchanged: '错误数不变' }

const matches = { exact: '错误类型一致', partial: '错误类型部分相同', different: '错误类型不同', unknown: '暂无可比误判' }
const replayOutcomes = { improved: '改善', unchanged: '无改善', regressed: '退化或新增误判' }

function Comparison({ item }: { item: Experience }) {
  const { before, after } = item
  return <div style={{ overflowWrap: 'anywhere' }}>
    <Tag color={item.passed ? 'green' : 'orange'}>{item.passed ? '回归门禁通过' : '回归门禁未通过'}</Tag>
    <strong>{outcomes[item.outcome]}</strong> · v{before.version} → v{after.version} · {item.model_id}
    <div>漏检 {before.fn} → {after.fn}，误检 {before.fp} → {after.fp} · 修复 {item.fixed}，新增 {item.introduced}</div>
    <div>{Object.entries(item.changes).map(([key, value]) =>
      <Tag key={key}>{key} {item.base_params[key]} → {value}</Tag>)}</div>
    <details><summary>OK {item.ok} · NG {item.ng} · 去重后 {item.unique_images} 张 · 查看依据</summary>
      <div>方案 {item.solution_id}</div>
      <div>基线 {before.run_id}</div>
      <div>复测 {after.run_id}</div>
    </details>
  </div>
}

function ReviewPlan({ result }: { result: JointResult }) {
  const { plan, peers } = result
  if (!plan) return <p><strong>建议下一步</strong>　{result.decision}</p>
  return <>
    <p><strong>露娜的验证计划</strong>　<Tag color={plan.gate_status === 'pass' ? 'green' : 'orange'}>
      {plan.gate_status === 'pass' ? '回归门禁通过' : '回归门禁未通过'}
    </Tag></p>
    {plan.checks.map(check => <div key={check.evidence}>
      <Tag title={check.source_id}>{check.source} → {check.target}</Tag>{check.evidence}
    </div>)}
    {!!peers?.length && <details open={!!(plan.objections || plan.incomplete)}>
      <summary>互审意见 · 异议或存疑 {plan.objections} 项 · 未完成 {plan.incomplete} 项</summary>
      {peers.map(peer => <div key={peer.source} style={{ marginBlock: 8 }}>
        <strong>{peer.source} → {peer.target}</strong>
        {peer.position ? <>
          <Tag color={peer.position === 'agree' ? 'green' : 'orange'}>
            {{ agree: '赞同', challenge: '异议', uncertain: '存疑' }[peer.position]}
          </Tag>{peer.reason}
          <div>建议验证 · {peer.verify}</div>
        </> : <span className="muted">{peer.status === 'skipped' ? '缺少首轮意见，已跳过'
          : peer.status === 'oversized' ? '摘要过长，已跳过'
          : peer.status === 'invalid' ? '回复格式无效' : peer.status === 'timeout' ? '互审超时' : '互审未完成'}</span>}
      </div>)}
    </details>}
    <ol>{plan.steps.map(step => <li key={step}>{step}</li>)}</ol>
  </>
}

function ReviewCard({ review, inspect }: { review: ExperimentReview; inspect: (target: ReviewTarget) => void }) {
  const diagnosis = review.diagnosis
  function sampleLink(sample: DiagnosisSample, expected: string, label: string) {
    return <div key={sample.file}>
      {label} · <Button type="link" size="small" style={{ height: 'auto', whiteSpace: 'normal', maxWidth: '100%' }}
        onClick={() => inspect({ file: sample.file, run: review.run_id!, expected })}>{sample.file}</Button>
      得分 {sample.score ?? '—'} · {sample.boxes} 个框 · {sample.gray_range
        ? '灰度 ' + sample.gray_range.join('–') + '，均值 ' + sample.gray_mean : '原图统计不可用'}
      {sample.image_quality?.hints.map(hint => <div className="muted" key={hint}>{hint}</div>)}
    </div>
  }
  const current = review.gate?.candidate
  const previous = review.gate?.baseline
  return <section className="card" style={{ marginBlock: 12, overflowWrap: 'anywhere' }}>
    <Tag color={review.ready ? 'blue' : 'orange'}>{review.ready ? '可试跑' : '需要处理'}</Tag>
    <strong>v{review.version} 回归检查</strong>
    {review.model && <p>{review.model} · OK {review.ok} · NG {review.ng} · 去重后 {review.unique_images} 张</p>}
    {review.missing.length > 0 && <p>待确认需求：{review.missing.join('、')}</p>}
    {review.warnings.map(text => <p className="muted" key={text}>{text}</p>)}
    {current && <p>
      {previous && <>v{previous.version} 漏检 {previous.fn} / 误检 {previous.fp} → </>}
      v{current.version} 漏检 {current.fn} / 误检 {current.fp}
    </p>}
    <Strategy steps={review.strategy} />
    {diagnosis && review.run_id && <>
      <strong>按图片内容去重后的误判分布</strong>
      {diagnosis.groups.map(group => <div key={group.expected} style={{ marginBlock: 8 }}>
        <Tag color={group.count ? 'orange' : 'default'}>{group.kind} {group.count} / {group.total} 张 {group.expected}
          （{group.rate === null ? '无法计算' : percent(group.rate)}）</Tag>
        {!!group.count && <>
          无预测框 {group.no_box} 张
          {group.types.map(([name, count]) => <span key={name}> · {name} {count} 张</span>)}
          {group.examples.map(sample => sampleLink(sample, group.expected, '误判'))}
          {group.control && sampleLink(group.control, group.expected, '同类判对')}
        </>}
      </div>)}
      <div className="muted">选取误判得分最低和最高的图片。灰度和预测框仅供排查，不能单独确认根因。</div>
      <ul>{diagnosis.advice.map(item => <li key={item}>{item}</li>)}</ul>
    </>}
    {review.run_id && <details>
      <summary>查看当前误判和版本变化（{review.errors.length} 条误判）</summary>
      <div className="mono">{review.run_id}</div>
      {review.errors.map(item => <div key={item.file}>
        <Button size="small" type="link" onClick={() => inspect({ file: item.file, run: review.run_id!, expected: item.expected })}>看图复核</Button>
        {item.kind === 'false_negative' ? '漏检' : '误检'} · {item.file} · 期望 {item.expected}，实际 {item.actual}
      </div>)}
      {previous && <>
        <div>相比 v{previous.version} 修复：{review.gate?.fixed?.join('、') || '无'}</div>
        <div>新增误判：{review.gate?.introduced?.join('、') || '无'}</div>
      </>}
    </details>}
    <ol>{review.steps.map(text => <li key={text}>{text}</li>)}</ol>
  </section>
}

export function ExperimentPanel({ sid, version, onError, onApplied }: Props) {
  const [open, setOpen] = useState(false)
  const [busy, setBusy] = useState(false)
  const [job, setJob] = useState<Job | null>(null)
  const [joint, setJoint] = useState<Job | null>(null)
  const [route, setRoute] = useState<ReviewRoute | null>(null)
  const [localReview, setLocalReview] = useState(false)
  const [review, setReview] = useState<ExperimentReview>()
  const [history, setHistory] = useState<Experiment[]>([])
  const [target, setTarget] = useState<ReviewTarget>()
  const [selected, setSelected] = useState('')
  const [budget, setBudget] = useState(4)
  const [goalEvidence, setGoalEvidence] = useState<string>()
  const [maxFn, setMaxFn] = useState<number | null>(0)
  const [maxFp, setMaxFp] = useState<number | null>(0)
  const targeted = !!goalEvidence && goalEvidence === review?.evidence_id
  const goal = targeted && maxFn !== null && maxFp !== null &&
    Number.isInteger(maxFn) && Number.isInteger(maxFp) &&
    maxFn >= 0 && maxFn <= (review?.ng ?? 0) && maxFp >= 0 && maxFp <= (review?.ok ?? 0)
    ? { max_fn: maxFn, max_fp: maxFp } : undefined
  const [custom, setCustom] = useState('')
  const [revision, setRevision] = useState(0)
  const report = history.find(e => e.id === selected) ?? history[0]
  const baseline = report?.rows.find(r => r.index === 0)
  const stale = review?.ready && review.context_id !== report?.context_id
  const best = report?.rows.find(r => r.index === report.recommended)

  useEffect(() => {
    if (!open) return
    let active = true
    setBusy(true)
    setReview(undefined)
    endpoints.experiments(sid).then(data => {
      if (!active) return
      setReview(data.review)
      setJoint(data.joint_review)
      setLocalReview(data.local_review)
      setRoute(data.review_route)
      setHistory(data.experiments)
      setJob(data.active)
    }).catch(e => { if (active) onError(e) }).finally(() => { if (active) setBusy(false) })
    return () => { active = false }
  }, [sid, open, version, revision, onError])

  const preview = review?.experience_preview
  const saved = review?.experiences?.some(item => item.id === preview?.id)
  const disabled = busy || !!job || !review?.ready || review.version !== version

  const reviewing = joint?.status === 'queued' || joint?.status === 'running'
  const result = joint?.status === 'succeeded' ? joint.result as JointResult : null

  function startReview(useModel: boolean, crossReview = false, automatic?: ReviewRoute) {
    const id = review?.evidence_id
    if (!id || disabled || reviewing) return
    Modal.confirm({
      title: automatic ? (automatic.primary_calls ? '确认向主模型发送以下统计数据？' : '按推荐方式评审？') : crossReview ? '启用两轮本地模型互审？' : useModel ? '启用本地模型联合评审？' : '启动四角色规则评审？',
      content: automatic ? <div style={{ overflowWrap: 'anywhere' }}>
        <p>{automatic.reason}</p>
        <div>最多 {automatic.local_calls} 次本地请求，{automatic.primary_calls} 次主模型请求。</div>
        {automatic.local_model && <div>本地模型 · {automatic.local_model}</div>}
        {!!automatic.primary_calls && <>
          <strong>{automatic.destination} · {automatic.model}</strong>
          <p>仅发送以下计数和门禁状态，不含原图、文件名、历史对话或本地模型意见。主模型可能计费。</p>
          <div className="mono">{JSON.stringify(automatic.summary)}</div>
        </>}
      </div> : (crossReview ? '首轮独立分析，第二轮互相审查统计摘要和首轮建议，最多 8 次本地请求。不发送原图、文件名或对话。'
          : useModel ? '四个角色分别向本地模型发送统计摘要，不包含原图、文件名或对话。' : '仅在本机并行核对检测证据，不调用模型。') +
        '结果保存在任务记录中，不会启动实验或修改方案。',
      okText: automatic?.primary_calls ? '同意发送并评审' : '启动评审', cancelText: '取消',
      async onOk() {
        setBusy(true)
        try {
          const data = automatic
            ? await endpoints.startRoutedReview(sid, id, automatic.id, !!automatic.primary_calls)
            : await endpoints.startJointReview(sid, id, useModel, crossReview)
          setJoint(data.job)
        }
        catch (e) { onError(e); setRevision(n => n + 1) }
        finally { setBusy(false) }
      },
    })
  }

  function saveExperience(item: Experience) {
    Modal.confirm({
      title: '保存这次版本对比到当前项目？',
      content: <><Comparison item={item} /><p>仅记录回归结果与适用条件摘要，不复制原图。记录不会修改方案或触发训练。</p></>,
      okText: '保存经验', cancelText: '取消',
      async onOk() {
        setBusy(true)
        try {
          await endpoints.saveExperience(sid, item.id)
          message.success('已保存到项目检测经验')
        } catch (e) { onError(e) }
        finally { setBusy(false); setRevision(n => n + 1) }
      },
    })
  }

  function start(plan?: Record<string, number>[], baselineOnly = false, experience?: Experience) {
    const context = review?.context_id
    if (!context || !review.ready || review.version !== version) return
    let patches: unknown[] | undefined = plan
    if (!baselineOnly && !plan && custom.trim()) {
      try {
        patches = JSON.parse(custom)
        if (!Array.isArray(patches) || !patches.length || patches.length > 8) throw new Error()
      } catch {
        message.error('请填写含 1 至 8 组参数的 JSON 数组，或留空自动生成')
        return
      }
    }
    Modal.confirm({
      title: baselineOnly ? '仅复测当前版本？' : '在完整回归集上批量试跑？',
      content: baselineOnly ? <div>仅在完整回归集上运行 v{version} 一次，保存评估结果，不修改方案。</div> : <div>将运行 v{version} 和{patches ? patches.length + ' 组候选' : '自动生成的候选'}，保留运行及评估记录。当前方案不会被修改。
        {patches && <div className="mono" style={{ overflowWrap: 'anywhere' }}>{JSON.stringify(patches)}</div>}
      </div>,
      okText: '开始实验', cancelText: '取消',
      async onOk() {
        setBusy(true)
        try { setJob((await endpoints.startExperiment(sid, version, experience ? undefined : patches, context, baselineOnly, experience?.id)).job) }
        catch (e) { onError(e); setRevision(n => n + 1) }
        finally { setBusy(false) }
      },
    })
  }

  function startAdaptive() {
    const context = review?.context_id
    const evidence = review?.evidence_id
    if (!context || !evidence || disabled || (targeted && !goal)) return
    Modal.confirm({
      title: '确认多轮调参预算？',
      content: <div>
        <p>在 v{version} 的 {review.unique_images} 张回归图上复测一次基线，再试跑最多 {budget} 组候选，共不超过 {budget + 1} 次完整检测。</p>
        {goal && <p>漏检不超过 {goal.max_fn} 张，误检不超过 {goal.max_fp} 张。基线或保留候选达标即停，未达标不推荐采用。</p>}
        <p>从诊断建议出发，每轮调整一个参数。只沿修复误判且未新增错误的方向继续，可能组合多轮改动。遇到新增错误时回退并尝试其他候选或缩小步长。</p>
        <p>可取消。只保存运行和评估记录，采用结果需要另外确认。</p>
      </div>,
      okText: '开始多轮调参', cancelText: '取消',
      async onOk() {
        setBusy(true)
        try { setJob((await endpoints.startAdaptive(sid, version, context, evidence, budget, goal)).job) }
        catch (e) { onError(e); setRevision(n => n + 1) }
        finally { setBusy(false) }
      },
    })
  }

  function adopt() {
    if (!best || stale || !review?.ready) return
    Modal.confirm({
      title: '采用推荐参数并生成新版本？',
      content: changes(best) + (best.introduced?.length ? '。新增误判：' + best.introduced.join('、') : '') + '。新版本需要重新试跑并通过部署检查。',
      okText: '确认采用', cancelText: '取消',
      async onOk() {
        setBusy(true)
        try {
          const data = await endpoints.adoptExperiment(sid, report.id)
          message.success('已生成 v' + data.version.version + '，请重新试跑')
          setSelected('')
          setReview(undefined)
          setRevision(n => n + 1)
          onApplied()
        } catch (e) { onError(e) }
        finally { setBusy(false) }
      },
    })
  }

  return <>
    <Button size="small" onClick={() => setOpen(true)}>参数实验</Button>
    <Modal title={'参数实验 · v' + version} open={open} width={780} footer={null} onCancel={() => { setTarget(undefined); setOpen(false) }}>
      <Button size="small" onClick={() => setRevision(n => n + 1)} disabled={busy}>重新检查</Button>
      <Button size="small" style={{ marginLeft: 8 }} disabled={busy || !!job || !review?.ready || review.version !== version}
        onClick={() => start(undefined, true)}>仅复测当前版本</Button>
      {review && <ReviewCard review={review} inspect={setTarget} />}
      {review?.evidence_id && <section className="card" style={{ marginBlock: 12, overflowWrap: 'anywhere' }}>
        <strong>联合评审</strong>
        {route && !reviewing && <div style={{ marginBlock: 10 }}>
          <div>{route.reason}</div>
          <p className="muted">自动评审预算 {route.budget} 次 · 本地最多 {route.local_calls} 次 · 主模型最多 {route.primary_calls} 次</p>
          <Button type="primary" size="small" disabled={disabled} onClick={() => startReview(false, false, route)}>
            查看并确认推荐方式
          </Button>
        </div>}
        {reviewing && joint ? <JobProgress key={joint.id} initial={joint} label="联合评审" onError={onError}
          onFinish={() => setRevision(n => n + 1)} /> : <>
          <Button size="small" style={{ marginLeft: 10 }} disabled={disabled} onClick={() => startReview(false)}>规则评审</Button>
          {localReview && <Button size="small" style={{ marginLeft: 8 }} disabled={disabled}
            onClick={() => startReview(true)}>本地模型单轮评审</Button>}
          {localReview && <Button size="small" style={{ marginLeft: 8 }} disabled={disabled}
            onClick={() => startReview(true, true)}>本地模型两轮互审</Button>}
        </>}
        {result && result.evidence_id === review.evidence_id && <>
          <p>v{result.version} · {result.run_id}</p>
          {result.requests && <p className="muted">
            已分派模型请求 {result.requests.local + result.requests.primary} / {result.requests.limit}
           　· 本地 {result.requests.local}　· 主模型 {result.requests.primary}
          </p>}
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit,minmax(min(100%,270px),1fr))', gap: 12 }}>
            {result.roles.map(role => <div key={role.name}>
              <strong>{role.name}</strong>
              {role.analysis_status && role.analysis_status !== 'ok' && <Tag color="orange">
                {role.analysis_status === 'timeout' ? '分析超时' : '分析未完成'}，请重新评审
              </Tag>}
              {role.fork && <div className="muted" title={role.fork.id}>
                {role.fork.focus}
                <div>只读上下文 {role.fork.id.slice(0, 8)} · {role.fork.limit
                  ? '本地请求 ' + role.fork.used + ' / ' + role.fork.limit : '仅规则'}</div>
              </div>}
              {role.facts.map(fact => <div key={fact}>{fact}</div>)}
              {role.status && <p className="muted">{role.status === 'ok' ? '本地模型建议 · ' + role.suggestion :
                role.status === 'oversized' ? '摘要过长，未发送本地模型' :
                role.status === 'timeout' ? '本地模型超时，仅显示规则结果' : '本地模型未返回建议，仅显示规则结果'}</p>}
            </div>)}
          </div>
          {result.route && <p>本次路由 · {result.route.reason}</p>}
          {result.primary && <div>
            <strong>主模型独立复核 · {result.route?.model}</strong>
            <p>{result.primary.status === 'ok' ? result.primary.suggestion : result.primary.status === 'skipped'
              ? '本地分析未全部完成，未向主模型发送请求。' : '主模型未返回有效建议，保留已有评审结果。'}</p>
          </div>}
          <ReviewPlan result={result} />
        </>}
      </section>}
      {review && review.version !== version && <p>方案版本已变化，请刷新方案后再试。</p>}
      {(preview || !!review?.experiences?.length) && <section className="card" style={{ marginBlock: 12 }}>
        <strong>项目检测经验</strong>
        {preview && !saved && <div style={{ marginBlock: 10 }}>
          <Comparison item={preview} />
          <Button size="small" disabled={disabled} onClick={() => saveExperience(preview)}>保存本次复测经验</Button>
        </div>}
        {review?.experiences?.map(item => <div key={item.id} style={{ marginBlock: 10 }}>
          <Comparison item={item} />
          {item.caution && <Tag color="orange">历史风险 · 仅供复盘</Tag>}
          {item.error_match && <Tag>{matches[item.error_match]}</Tag>}
          {item.replays && <div style={{ marginBlock: 6 }}>
            {item.replays.total
              ? <>本方案复验 · {item.replays.total} 份回归集，改善 {item.replays.improved}，无改善 {item.replays.unchanged}，退化或新增误判 {item.replays.regressed}</>
              : '本方案暂无可核验的复验结果'}
            {item.replays.current && <strong> · 当前回归集复验{replayOutcomes[item.replays.current]}</strong>}
          </div>}
          <Tag>{item.same_set ? '同一回归集' : '回归集不同'}</Tag>
          {item.reason ? <span className="muted">仅供复盘 · {item.reason}</span> :
            <Button size="small" disabled={disabled} onClick={() => start([item.changes], false, item)}>在当前回归集对照试跑</Button>}
        </div>)}
        <p className="muted">最多显示 5 条。按基线误检和漏检类型匹配。统计本方案最近 20 次实验，每份回归集只计最近一次可核验的复验。不同回归集可能重叠。</p>
      </section>}
      {!!review?.diagnosis?.patches.length && <section className="card">
        <strong>建议的单参数对照实验</strong>
        <p>{review.diagnosis.patches.map(patch => <Tag key={JSON.stringify(patch)}>{changes({ changes: patch })}</Tag>)}</p>
        <Button disabled={busy || !!job || !review.ready || review.version !== version}
          onClick={() => start(review.diagnosis!.patches)}>确认实验计划…</Button>
        <span className="muted"> 仅使用上面的建议，逐组与当前版本对照。</span>
      </section>}
      {!!review?.diagnosis?.patches.length && review.evidence_id && <section className="card" style={{ marginBlock: 12 }}>
        <strong>多轮调参</strong>
        <p>根据剩余误判选择参数。达标、连续三组未改善、没有可用候选或预算耗尽时停止。</p>
        <Checkbox checked={targeted} disabled={disabled} onChange={e => {
          setGoalEvidence(e.target.checked ? review.evidence_id ?? undefined : undefined)
          setMaxFn(0)
          setMaxFp(0)
        }}>设定回归目标</Checkbox>
        {targeted && <div style={{ marginBlock: 10 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
            漏检上限 <InputNumber aria-label="漏检张数上限" min={0} max={review.ng} disabled={disabled}
              value={maxFn} onChange={setMaxFn} /> 张
            误检上限 <InputNumber aria-label="误检张数上限" min={0} max={review.ok} disabled={disabled}
              value={maxFp} onChange={setMaxFp} /> 张
          </div>
          <p className="muted">{goal ? '仅按当前回归集判断。未达标保留实验记录，不推荐采用。' :
            '请填写两项非负整数，分别不超过 NG 和 OK 样本数。'}</p>
        </div>}
        <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
          候选上限
          <Select aria-label="多轮调参候选上限" value={budget} disabled={disabled} onChange={setBudget}
            options={Array.from({ length: 8 }, (_, i) => ({ value: i + 1, label: (i + 1) + ' 组' }))} />
          <Button disabled={disabled || reviewing || (targeted && !goal) || !review.ok || !review.ng || review.unique_images !== review.ok + review.ng}
            onClick={startAdaptive}>确认多轮调参…</Button>
        </div>
      </section>}
      <p>单轮实验可留空自动搜索，或填写最多 8 组参数补丁。每组都从当前版本开始。</p>
      <Input.TextArea rows={2} disabled={busy || !!job} value={custom} onChange={e => setCustom(e.target.value)}
        placeholder={'例如 [{"min_area":8},{"min_area":32}]，YOLO 可使用 [{"conf":0.35}]'} />
      <div style={{ marginBlock: 12 }}>
        {job ? <JobProgress key={job.id} initial={job} label="实验" onError={onError} onFinish={() => {
          setSelected('')
          setJob(null)
          setRevision(n => n + 1)
        }} /> : <Button type="primary" loading={busy} disabled={!review?.ready || review.version !== version} onClick={() => start()}>开始实验</Button>}
      </div>
      {report && <>
        <Select style={{ width: '100%' }} value={report.id} onChange={setSelected}
          options={history.map(e => ({ value: e.id, label: e.created_at.slice(0, 19).replace('T', ' ') +
            ' · v' + e.context.version + ' · ' + e.context.model_id + ' · ' + e.context.size + ' 张 · ' + e.id.slice(4, 12) }))} />
        {report.experience_id && <div className="mono" style={{ overflowWrap: 'anywhere' }}>来源经验 {report.experience_id}</div>}
        {report.adaptive && <details open>
          <summary>多轮调参 · 已试跑 {report.adaptive.used} / {report.adaptive.budget} 组候选</summary>
          {report.adaptive.goal && <p>
            <Tag color={report.adaptive.goal.met ? 'green' : 'orange'}>
              {report.adaptive.goal.met ? '回归目标达成' : '回归目标未达成'}
            </Tag>
            保留结果漏检 {report.adaptive.goal.fn} 张（上限 {report.adaptive.goal.max_fn}），
            误检 {report.adaptive.goal.fp} 张（上限 {report.adaptive.goal.max_fp}）
          </p>}
          <ol>
            {report.adaptive.rounds.slice(1).map(step => {
              const row = report.rows.find(r => r.index === step.index)
              return <li key={step.index} style={{ marginBlock: 8 }}>
                {step.reason} · 从{step.parent ? '候选 ' + step.parent : '基线'}出发
                <div>{row && changes(row)} · 本轮修复 {step.fixed}，新增 {step.introduced}</div>
                <div>{step.decision}</div>
                {step.best !== undefined && <div className="muted">
                  当前保留{step.best ? '候选 ' + step.best : '基线'} · 连续未改善 {step.stale ?? 0} 组
                </div>}
              </li>
            })}
          </ol>
        </details>}
        <p>{report.note}。按漏检、误检升序排列。调参结果需用独立样本复核。</p>
        <Table<Trial> size="small" pagination={false} rowKey="run_id" dataSource={report.rows}
          expandable={{
            rowExpandable: r => r.index !== 0 && !!r.fixed && !!r.introduced,
            expandedRowRender: r => <div style={{ overflowWrap: 'anywhere' }}>
              <div className="mono">{r.run_id}</div>
              {(['fixed', 'introduced'] as const).map(key => <div key={key}>
                {key === 'fixed' ? '相对基线修复' : '新增误判'}：
                {r[key]?.length ? r[key].map(file => <Button key={file} size="small" type="link"
                  style={{ whiteSpace: 'normal', height: 'auto', maxWidth: '100%' }}
                  disabled={!baseline} onClick={() => setTarget({ file, run: baseline!.run_id, candidate: r.run_id, change: key })}>
                  {file}
                </Button>) : '无'}
              </div>)}
            </div>,
          }}
          columns={[
            { title: '参数变化', render: (_, r) => <span title={r.run_id}>
              {r.index === 0 ? <Tag>基线</Tag> : changes(r)}
              {r.index === report.recommended && <Tag color="green">推荐</Tag>}
              {!!r.introduced?.length && <Tag color="orange">新增误判 {r.introduced.length}</Tag>}
            </span> },
            { title: '漏检', dataIndex: 'fn' }, { title: '误检', dataIndex: 'fp' },
            { title: '准确率', dataIndex: 'accuracy', render: percent },
            { title: '召回率', dataIndex: 'recall', render: percent },
          ]} />
        {best && <Button style={{ marginTop: 12 }} disabled={busy || !!job || stale || !review?.ready || review.version !== version || version !== report.context.version}
          onClick={adopt}>{stale || version !== report.context.version ? '实验输入已变化，请重新实验' : '采用推荐参数'}</Button>}
      </>}
    </Modal>
    {target && <SampleReview target={target} close={(drafted) => { setTarget(undefined); if (drafted) setOpen(false) }} />}
  </>
}

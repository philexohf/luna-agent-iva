import type { StrategyStep } from '../api/types'

export function Strategy({ steps }: { steps?: StrategyStep[] }) {
  if (!steps?.length) return null
  const [first, ...rest] = steps
  return <section aria-label="排查建议" className="card" style={{ marginBlock: 12 }}>
    <strong>优先建议 · {first.title}</strong>
    <div style={{ marginBlock: 6 }}>{first.evidence}</div>
    <div>验证方法 · {first.verify}</div>
    {rest.length > 0 && <details style={{ marginTop: 8 }}>
      <summary style={{ cursor: 'pointer' }}>后续排查（{rest.length}）</summary>
      <ol style={{ paddingInlineStart: 22 }}>
        {rest.map((item, i) => <li key={item.code + i} style={{ marginBottom: 8 }}>
          <strong>{item.title}</strong>
          <div>{item.evidence}</div>
          <div>{item.verify}</div>
        </li>)}
      </ol>
    </details>}
    <small className="muted">以上为待验证的建议，未修改方案或启动实验。</small>
  </section>
}

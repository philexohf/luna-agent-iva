import { getToken } from './client'
import { endpoints } from './endpoints'

export interface ReviewTarget { file: string; run: string; candidate?: string; expected?: string; change?: 'fixed' | 'introduced' }

export async function loadInspection({ file, run, candidate }: ReviewTarget, signal: AbortSignal) {
  const results = await Promise.all((candidate ? [run, candidate] : [run]).map(id => endpoints.inspectSample(id, file)))
  const first = results[0]
  if (results.some(r => r.sha256 !== first.sha256 || r.file !== file)) throw new Error('运行样本不一致，无法对比')
  const token = getToken()
  const response = await fetch(endpoints.runSampleUrl(run, first.index), {
    signal, headers: token ? { Authorization: 'Bearer ' + token } : {},
  })
  if (!response.ok) throw new Error('原始样本不可用')
  return { results, blob: await response.blob() }
}

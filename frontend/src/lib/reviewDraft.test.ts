// @vitest-environment jsdom
import { afterEach, expect, it, vi } from 'vitest'
import { reviewImage, reviewPrompt } from './reviewDraft'
import type { SampleInspection } from '../api/types'

afterEach(() => vi.restoreAllMocks())

const sample: SampleInspection = {
  file: 'private/sample.png', run_id: 'base', width: 80, height: 40, index: 0, sha256: 'hash',
  verdict: 'OK', score: 0, orientation: 1, regions: [], region_count: 0,
  gray_mean: 100, gray_range: [0, 255], params: {},
}

it('compares predictions without including the local sample path', () => {
  const pair = [sample, { ...sample, run_id: 'trial', verdict: 'NG' }]
  const target = { file: sample.file, run: 'base', candidate: 'trial' }
  const prompt = reviewPrompt(pair, { ...target, change: 'fixed' })
  expect(prompt).toContain('人工标注 NG')
  expect(prompt).toContain('基线 base 判定 OK')
  expect(prompt).toContain('候选 trial 判定 NG')
  expect(prompt).not.toContain(sample.file)
  expect(reviewPrompt(pair, { ...target, change: 'introduced' })).toContain('人工标注 OK')
})

it('uses original dimensions and rejects oversized PNG drafts', () => {
  const img = new Image()
  expect(() => reviewImage(img)).toThrow('等待原图')
  Object.defineProperties(img, { naturalWidth: { value: 80 }, naturalHeight: { value: 40 } })
  const drawImage = vi.fn()
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue({ drawImage } as unknown as CanvasRenderingContext2D)
  const encode = vi.spyOn(HTMLCanvasElement.prototype, 'toDataURL').mockReturnValue('data:image/png;base64,AAAA')
  expect(reviewImage(img)).toBe('data:image/png;base64,AAAA')
  expect(drawImage).toHaveBeenCalledWith(img, 0, 0)
  expect(encode.mock.contexts[0]).toMatchObject({ width: 80, height: 40 })
  encode.mockReturnValue('data:image/png;base64,' + 'A'.repeat(8_000_000))
  expect(() => reviewImage(img)).toThrow('超出聊天限制')
})

import { useEffect, useRef, useState } from 'react'
import { AudioOutlined } from '@ant-design/icons'

interface VoiceInputProps {
  onText: (text: string) => void
  disabled?: boolean
}

type SpeechRecognitionLike = {
  lang: string
  continuous: boolean
  interimResults: boolean
  maxAlternatives: number
  start: () => void
  stop: () => void
  onresult: ((event: any) => void) | null
  onend: (() => void) | null
  onerror: ((event: any) => void) | null
}

function getSpeechRecognitionCtor(): (new () => SpeechRecognitionLike) | null {
  if (typeof window === 'undefined') return null
  const w = window as any
  return w.SpeechRecognition || w.webkitSpeechRecognition || null
}

function speechErrorMessage(code: string): string {
  if (code === 'not-allowed' || code === 'service-not-allowed') return '麦克风权限未授权'
  if (code === 'no-speech') return '未检测到语音'
  if (code === 'audio-capture') return '未找到可用麦克风'
  if (code === 'network') return '语音服务不可达'
  if (code === 'aborted') return '语音输入已取消'
  return `语音识别失败：${code || '未知错误'}`
}

export function VoiceInput({ onText, disabled }: VoiceInputProps) {
  const [supported] = useState(() => !!getSpeechRecognitionCtor())
  const [listening, setListening] = useState(false)
  const [hint, setHint] = useState('')
  const recRef = useRef<SpeechRecognitionLike | null>(null)
  const clearTimerRef = useRef<number | null>(null)

  const clearHintLater = () => {
    if (clearTimerRef.current) window.clearTimeout(clearTimerRef.current)
    clearTimerRef.current = window.setTimeout(() => setHint(''), 3000)
  }

  useEffect(() => {
    return () => {
      if (clearTimerRef.current) window.clearTimeout(clearTimerRef.current)
      try {
        recRef.current?.stop()
      } catch {
        /* ignore */
      }
    }
  }, [])

  const toggle = () => {
    if (disabled) return
    if (listening) {
      try {
        recRef.current?.stop()
      } catch {
        /* ignore */
      }
      setListening(false)
      return
    }
    const Ctor = getSpeechRecognitionCtor()
    if (!Ctor) {
      setHint('当前浏览器不支持语音输入，请使用 Chrome / Edge')
      clearHintLater()
      return
    }
    const rec = new Ctor()
    rec.lang = 'zh-CN'
    rec.continuous = false
    rec.interimResults = true
    rec.maxAlternatives = 1
    let finalText = ''
    let hadError = false
    rec.onresult = (event: any) => {
      let finalPart = ''
      let interim = ''
      for (let i = 0; i < event.results.length; i++) {
        const result = event.results[i]
        const transcript = result[0]?.transcript || ''
        if (result.isFinal) finalPart += transcript
        else interim += transcript
      }
      finalText = finalPart
      setHint((finalPart + interim).trim())
    }
    rec.onerror = (event: any) => {
      hadError = true
      setListening(false)
      setHint(speechErrorMessage(String(event?.error || '')))
      clearHintLater()
    }
    rec.onend = () => {
      setListening(false)
      if (!hadError) {
        const text = finalText.trim()
        if (text) onText(text)
        setHint('')
      }
    }
    recRef.current = rec
    try {
      rec.start()
      setListening(true)
      setHint('正在听…')
    } catch {
      setListening(false)
      setHint('语音输入启动失败')
      clearHintLater()
    }
  }

  const title = !supported
    ? '当前浏览器不支持语音输入（请使用 Chrome / Edge）'
    : listening
      ? '停止录音'
      : '语音输入'

  return (
    <span className="voice-wrap">
      <button
        type="button"
        className={`plus-btn mic-btn ${listening ? 'listening' : ''}`}
        title={title}
        aria-label={listening ? '停止语音输入' : '语音输入'}
        aria-pressed={listening}
        onClick={toggle}
        disabled={disabled || !supported}
      >
        <AudioOutlined spin={listening} />
      </button>
      {hint && <span className="voice-hint">{hint}</span>}
    </span>
  )
}

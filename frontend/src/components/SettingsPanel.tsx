import { useEffect, useState } from 'react'
import { Button, Input, Modal, Tag, message } from 'antd'
import { endpoints } from '../api/endpoints'

interface ProviderInfo {
  id: string
  model: string
  base_url: string
  api_key_env: string
  models: Array<{ id: string; label: string }>
}

interface Props {
  open: boolean
  onClose: () => void
  onSaved: () => void
  onUnauthorized: () => void
}

export function SettingsPanel({ open, onClose, onSaved, onUnauthorized }: Props) {
  const [providers, setProviders] = useState<ProviderInfo[]>([])
  const [provider, setProvider] = useState('deepseek')
  const [model, setModel] = useState('')
  const [baseUrl, setBaseUrl] = useState('')
  const [apiKey, setApiKey] = useState('')
  const [hasKey, setHasKey] = useState(false)
  const [edgeInfo, setEdgeInfo] = useState('')
  const [multimodal, setMultimodal] = useState(false)
  const [busy, setBusy] = useState(false)

  useEffect(() => {
    if (!open) return
    void endpoints
      .settings()
      .then((data) => {
        setProviders(data.providers || [])
        setProvider(data.provider || 'deepseek')
        setModel(data.model || '')
        setBaseUrl(data.base_url || '')
        setHasKey(data.has_api_key)
        setEdgeInfo(data.edge_mode === 'local'
          ? `当前对话仅使用本地模型 ${data.edge_model}。下方主模型设置在退出本地模式后生效。`
          : data.edge_mode === 'hybrid'
            ? `本地模型 ${data.edge_model} 处理摘要和并行分析。主模型可接收对话和分析结果。`
            : '')
        setMultimodal(data.multimodal)
        setApiKey('')
      })
      .catch((e) => {
        const err = e as Error & { status?: number }
        if (err.status === 401) onUnauthorized()
        else message.error(err.message || '读取设置失败')
      })
  }, [open, onUnauthorized])

  const currentProvider = providers.find((p) => p.id === provider)

  const changeProvider = (next: string) => {
    setProvider(next)
    const info = providers.find((p) => p.id === next)
    if (info) {
      setModel(info.model)
      setBaseUrl(info.base_url)
    }
  }

  const save = async () => {
    if (!provider.trim()) return message.warning('请选择 provider')
    setBusy(true)
    try {
      const data = await endpoints.updateSettings({
        provider: provider.trim(),
        model: model.trim(),
        base_url: baseUrl.trim(),
        ...(apiKey.trim() ? { api_key: apiKey.trim() } : {}),
      })
      message.success(`模型已更新：${data.provider} / ${data.model}`)
      setHasKey(data.has_api_key)
      setMultimodal(data.multimodal)
      setApiKey('')
      onSaved()
      onClose()
    } catch (e) {
      const err = e as Error & { status?: number }
      if (err.status === 401) onUnauthorized()
      else message.error(err.message || '保存失败')
    } finally {
      setBusy(false)
    }
  }

  return (
    <Modal open={open} title="模型设置" okText="保存" confirmLoading={busy} onOk={() => void save()} onCancel={onClose} width={560}>
      <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
        {edgeInfo && <div role="status">{edgeInfo}</div>}
        <div>
          <label className="muted">Provider</label>
          <select
            value={provider}
            onChange={(e) => changeProvider(e.target.value)}
            style={{ width: '100%', padding: 6, background: '#11151f', color: '#e6e9f0', border: '1px solid #2a3142', borderRadius: 6 }}
          >
            {providers.map((p) => (
              <option key={p.id} value={p.id}>{p.id}</option>
            ))}
            {!providers.some((p) => p.id === provider) && <option value={provider}>{provider}</option>}
          </select>
        </div>
        <div>
          <label className="muted">模型</label>
          <Input list="llm-model-options" value={model} onChange={(e) => setModel(e.target.value)} placeholder="deepseek-v4-pro" />
          <datalist id="llm-model-options">
            {(currentProvider?.models || []).map((m) => (
              <option key={m.id} value={m.id}>{m.label}</option>
            ))}
          </datalist>
          {currentProvider?.models?.length ? (
            <div className="muted" style={{ fontSize: 11, marginTop: 4 }}>
              预设：{currentProvider.models.map((m) => m.id).join(' / ')}
            </div>
          ) : null}
        </div>
        <div>
          <label className="muted">Base URL</label>
          <Input value={baseUrl} onChange={(e) => setBaseUrl(e.target.value)} placeholder={currentProvider?.base_url || ''} />
        </div>
        <div>
          <label className="muted">
            API Key {hasKey ? <Tag color="green">已配置</Tag> : <Tag color="orange">未配置</Tag>}
          </label>
          <Input.Password value={apiKey} onChange={(e) => setApiKey(e.target.value)} placeholder={hasKey ? '留空保持不变' : '输入 API Key'} />
          <div className="muted" style={{ fontSize: 11, marginTop: 4 }}>
            {currentProvider?.api_key_env ? <><span className="mono">{currentProvider.api_key_env}</span> · </> : null}
            多模态：{multimodal ? '是' : '否'}
          </div>
        </div>
        <div className="muted">保存后立即生效，无需重启。</div>
        <div style={{ display: 'flex', gap: 6, justifyContent: 'flex-end' }}>
          <Button size="small" onClick={() => setModel(currentProvider?.model || '')}>默认模型</Button>
        </div>
      </div>
    </Modal>
  )
}

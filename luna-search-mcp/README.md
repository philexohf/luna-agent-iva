# Luna Search MCP

独立的本地搜索服务，使用 Tavily [Search](https://docs.tavily.com/documentation/api-reference/endpoint/search) 和 [Extract](https://docs.tavily.com/documentation/api-reference/endpoint/extract)。IVA 仅在收到用户批准后调用对应工具。查询词和公开网址会提交给 Tavily，可能消耗账户额度。

## 启动

### 随工作台自动启动（推荐）

用 `python industrial_server.py` 启动工作台时，若 MCP 面板已保存并启用 `luna_search`，工作台会在启动后自动拉起本服务，并在退出时一并停止自己拉起的进程。自动拉起前先检查 `TAVILY_API_KEY` 或 `api_key_tavily.json`，两者都未配置时不会启动，状态与原因显示在 MCP 面板。`LUNA_AUTO_START_SEARCH=0` 可关闭自动启动。8765 已有本服务在运行时只标记为外部启动，不重复拉起，退出时也不停止它。宿主被强杀时由 Windows Job Object 兜底终止子进程。

MCP 面板通过 `GET /api/mcp/search/status` 单独查询本机服务。启动时每 1.5 秒查询，运行中或外部启动时每 15 秒查询，浏览器页面隐藏时暂停请求。切换为远程地址、禁用或删除配置会释放工作台托管的本地进程，外部启动的实例由启动者管理。

### 手动启动（独立部署）

在仓库根目录使用 Python 3.10+。已安装 IVA 完整开发依赖的环境通常可以直接运行。独立部署时先执行：

```bash
python -m pip install -r luna-search-mcp/requirements.txt
```

用单独的 PowerShell 窗口启动。优先读取环境变量 `TAVILY_API_KEY`，其次读取仓库根目录与 `api_key.json` 同级的 `api_key_tavily.json`，格式为 `{"keys":{"tavily":"YOUR_KEY"}}`。文件为明文，已加入 Git 忽略规则。两者均未配置时，交互终端会提示隐藏输入。按 Ctrl+C 结束服务。

```powershell
python luna-search-mcp/server.py
```

在另一个终端按 [IVA 快速开始](../README.md#快速开始) 启动工作台。已有服务请重启后刷新页面。首次使用新界面需重新构建 React 前端。

## 连接 IVA

1. 进入工作台的「MCP」，选择「添加联网搜索」。保持默认值并保存。
2. 点击测试连接，预期发现两个工具。连接测试不请求 Tavily，不验证上游密钥。
3. 对露娜说“搜索 OpenCV 官方文档中关于相机标定的说明，阅读原文后列出来源”。检查每次审批显示的查询词或网址。测试真实搜索会使用 Tavily 额度。

| 配置项 | 默认值 |
| --- | --- |
| ID 和名称 | 均为 `luna_search` |
| URL | `http://127.0.0.1:8765/mcp` |
| 传输 | `streamable_http` |
| 允许的工具 | `web_search,web_read` |
| token_ref | 默认留空，不能填 Tavily 密钥 |

默认组合使用 IVA 内置的本地 JSON 客户端，无需安装 Python MCP SDK。其他 MCP 服务仍使用官方 SDK。服务实现无状态 Streamable HTTP 的 JSON 响应模式，协议版本 `2025-06-18`，支持初始化、ping、工具发现与调用。无 SSE 推送。

## 工具与数据边界

| 工具 | 参数 | 返回 |
| --- | --- | --- |
| `web_search` | `query` 为 1–400 字符，`max_results` 为 1–10，默认 5 | 按来源 URL 去重的标题、URL 和摘要 |
| `web_read` | `url` 为单个公开 HTTP(S) 地址，`max_chars` 为 100–20000，默认 8000 | URL、Markdown 正文和 `truncated` 截断标记 |

- 默认只监听本机。共享计算机上建议在搜索服务和 IVA 两个进程中设置相同的独立随机令牌 `LUNA_SEARCH_TOKEN`，在工作台填写 `env:LUNA_SEARCH_TOKEN`。本地服务不执行 IVA 的审批流程，无令牌时其他本机进程也能调用。
- 服务仅向 Tavily 发出上游请求。地址过滤会拒绝显式私网 IP、常见内网后缀、用户凭据和部分敏感查询参数，不能识别所有私密域名和商业秘密。不要提交客户信息、图纸、内部地址、带签名链接或密钥。查询内容和结果还可能进入 IVA 的会话、审计和对话模型上下文。
- 未设置密钥时可测试工具发现，实际调用会提示配置 `TAVILY_API_KEY`。401 时区分本地令牌与上游密钥，429 时检查额度和频率。`TAVILY_API_KEY` 或密钥文件中的密钥含非 ASCII、空白或控制字符时直接报错，且不回显密钥；环境变量无效时会提示它覆盖了密钥文件。默认本地客户端不自动重试计费调用。
- 自动拉起的服务就绪后，工作台会自动刷新一次工具列表；若手动另起或重启了搜索服务，请在 MCP 面板重新测试连接以刷新工具列表。

## 离线回归

在安装 IVA 开发依赖的环境中运行 `python -m pytest -q tests/test_search_mcp.py tests/test_search_service.py`。测试使用临时本机端口和模拟上游响应，不需要真实密钥。

![Luna Agent](assets/luna_agent.jpg)

# 露娜工业智能体

面向工业视觉缺陷检测的对话式智能体和工作台。用对话把检测需求说清楚，智能体帮你补齐需求、设计检测方案、驱动相机和 PLC 采集样本并执行推理。方案有版本管理，误判漏判能沉淀成回归用例，最后可以打包部署到现场环境。

- 当前版本：v0.1.0
- 许可证：Apache-2.0
- 运行方式：Python 服务端 + React 工作台 / 命令行

## 主要功能

- 需求澄清：多轮对话收集项目需求，找出缺失的关键项并生成需求采集表，支持任务清单、分步确认和人工问答。
- 方案设计：生成可执行的检测方案，可以调参数、看版本 diff、回滚、对比多个候选方案，也支持方案预览。
- 视觉推理：内置确定性异常检测模型，也可以加载 ultralytics YOLO 的 `.pt` 权重；支持上传、注册、删除模型，输出叠加图和真值指标。
- 采集与设备联动：支持模拟相机、UVC 摄像头（如 Logitech C270）、模拟 PLC 和 Modbus TCP，能按「触发 → 采集 → 推理 → 信号回写」跑完一个周期。
- 质量回归：判定和报告只认 `RunRecord` 这一份证据；误判漏判记为反馈工单，加入回归集后可以和历史版本对比，还能导出只读诊断包。
- 知识库与工具：项目级、全局两级 RAG 知识库，可以接入 MCP 服务并动态注册工具。
- 技能（Skills）：内置需求澄清、方案设计、采集排障、模型评估与阈值、部署验收 5 个 SOP 技能，也支持全局和项目级自定义技能卡；运行时注入 system prompt，智能体按匹配技能读取并执行。技能回答“怎么做”，知识库负责“查资料”，MCP 负责“接外部工具”。
- 部署验收：检查目标环境，生成离线部署包（模型权重、独立脚本、校验清单），在目标环境自检并留下验收记录。
- 安全与审计：审批默认拒绝、路径作用域限制、凭据读取拦截、可选的登录认证和多用户隔离，关键操作有审计和计量记录。
- 工作台：深色三栏界面。左侧放项目、当前项目详情、记忆和工作区文件，中间是对话，右侧是方案、设备、任务、反馈、诊断、模型、部署和审计面板；顶部提供知识库、技能、MCP、状态机和刷新入口。

## 使用流程

1. 新建项目，填写工件、缺陷类型、判定标准、节拍、相机和交付环境等已知信息。
2. 智能体评估需求完整度，缺的内容通过对话和需求采集表补齐。
3. 生成检测方案，按需调整参数、对比候选方案并管理版本。
4. 用模拟相机或 UVC 摄像头采集样图，可以顺带触发推理。
5. 跑一次试运行，产出 `RunRecord`、叠加图、指标和报告。
6. 高风险操作需要人工确认，方案定稿后生成可追溯的版本。
7. 记录误判和漏判样本，加入回归集，与历史版本对比效果。
8. 生成离线部署包，在目标环境自检并完成验收。

## 系统结构

```text
frontend/ (React + Vite) ──HTTP/SSE──▶ industrial/server.py (FastAPI)
                                          ├─ industrial/  应用层：项目、方案、视觉、采集、PLC、反馈、诊断、部署
                                          └─ engine/      通用引擎：对话循环、工具、审批、任务、审计、RAG、MCP
```

目录说明：

```text
engine/               通用智能体引擎（对话循环、工具、审批、任务、审计、RAG、MCP 等）
industrial/           工业视觉应用层（项目、方案、视觉、采集、PLC、技能、反馈、诊断、部署、服务端）
frontend/             React 18 + Vite + Ant Design 工作台
tests/                单元测试、集成测试和边界测试
cli.py                命令行入口（serve / chat / projects / doctor）
industrial_server.py  Web 服务入口
```

## 模型与设备

### 大语言模型

兼容 OpenAI 协议，内置这些 provider 预设，可以在工作台「设置」或对话栏的模型下拉里切换：

| Provider | 说明 |
| --- | --- |
| `deepseek` | DeepSeek 系列模型 |
| `kimi` | Moonshot Kimi 系列 |
| `qwen` | 通义千问系列 |
| `glm` | 智谱 GLM 系列 |
| `minimax` | MiniMax 系列 |
| `openai` | OpenAI 系列 |
| `volcengine` | 火山方舟 / 豆包系列 |
| `ollama` | 本地模型（OpenAI 兼容接口） |

对话支持图片输入（data URL，单次最多 8 张，单张不超过 6 MB）。模型的视觉能力会自动识别，也可以用环境变量显式声明。

### 视觉模型

- `builtin-anomaly-v1`：内置模型，不需要额外依赖，适合快速验证和流程演示。
- YOLO：通过 `ultralytics` 加载 `.pt` 权重，自动选择 GPU 或 CPU，支持模型缓存以及 NMS 参数、置信度阈值配置。在「模型管理」里注册后，可用于试运行、方案导出和部署打包。
- 模型注册表是 `data/models/models.json`，权重放在 `data/models/<model_id>/`。

### 相机与 PLC

- 相机：`simulator` 模拟相机；`webcam` 走 OpenCV，UVC 摄像头可用，已适配 Logitech C270。
- PLC：`simulator` 模拟 PLC；`modbus_tcp` 支持线圈 FC01/FC05 和寄存器 FC03/FC06。
- 配置分别在 `data/devices/cameras.json` 和 `data/devices/plcs.json`，其他厂商的设备可以写适配器扩展。

## 快速开始

### 环境要求

- Python 3.10+
- Node.js 20+（构建前端工作台时需要）
- 可选：NVIDIA GPU + CUDA（加速 YOLO 推理）
- 可选依赖：`torch`、`torchvision`、`ultralytics`（YOLO 推理），`opencv-python`（UVC 摄像头），`mcp`（MCP 客户端）

### 安装

```bash
# Python 依赖（含引擎、视觉和开发依赖）
pip install -r requirements.txt

# 可选能力按需安装
pip install mcp
pip install opencv-python
pip install torch torchvision ultralytics  # YOLO 推理，按目标环境选 CPU 或 CUDA 版本

# 构建前端（首次或前端改动后）
cd frontend
npm install
npm run build
cd ..
```

### 配置 API Key

三种方式任选其一：

1. 在项目根目录创建 `api_key.json`，例如 `{"deepseek": "your-api-key"}`；
2. 设置环境变量，如 `DEEPSEEK_API_KEY`（各 provider 对应各自的变量名）；
3. 启动后在工作台左下角「设置」里填 provider、模型、Base URL 和 API Key，配置会保存到数据目录。

### 启动

```bash
# Web 服务（默认托管 frontend/dist，没构建时回退到 industrial/static）
python industrial_server.py --host 127.0.0.1 --port 8000 --data-dir data

# 或者用 CLI
python cli.py serve --port 8000
```

启动后浏览器打开 `http://127.0.0.1:8000/`。

### CLI

```bash
# 环境自检
python cli.py doctor

# 创建、列出项目
python cli.py projects --data-dir data --create "连接器端子" --spec '{"workpiece":"端子"}'

# 终端对话
python cli.py chat --data-dir data --project-id <pid> --message "帮我搭建缺陷检测方案" --confirm auto
# --confirm 可选 auto / deny（默认）/ interactive
```

### 前端开发模式

```bash
# 终端 A：后端
python industrial_server.py --port 8000

# 终端 B：Vite 热更新
cd frontend && npm run dev
# 打开 http://127.0.0.1:5173
```

## 配置

| 配置项 | 说明 |
| --- | --- |
| `--host` / `--port` | Web 服务监听地址和端口，默认 `127.0.0.1:8000` |
| `--data-dir` | 数据目录，默认 `data` |
| `DEEPSEEK_API_KEY` 等 | 各 LLM provider 的 API Key 环境变量 |
| `api_key.json` | 项目根目录的 API Key 文件，键名是 provider 名 |
| `LUNA_RAG_MODEL` | RAG 向量检索模型；不设置时默认用 BM25 |
| `LUNA_VISION_MODELS` | 显式声明支持图片输入的模型列表 |
| `auth_password` / `auth_users` | 可选的登录认证和多用户隔离 |
| `data/models/models.json` | 视觉模型注册表，包含模型类型、权重路径、类别和参数 |
| `data/devices/*.json` | 相机和 PLC 设备配置 |

运行期的 LLM 设置存在 `data/llm_settings.json`，对应的 API Key 在 `data/llm_api_keys.json`，接口不会回显明文。这个文件已在 `.gitignore` 里排除，注意保管。

## 工作台

- 左侧栏：项目列表、项目配置、需求采集、项目记忆和工作区文件。工作区文件归属当前项目，按目录分组显示缩略图，支持预览、删除和全部清空；空工作区可直接「去采集」。
- 中间对话区：多轮对话、任务清单、思考过程和 Markdown 渲染。输入框左下提供 `+` 上传图片、麦克风语音输入、规划/执行模式和模型切换，右侧提供会话记录、清空对话与 `↑` 发送。语音输入基于浏览器 Web Speech API（推荐 Chrome / Edge），识别文字自动追加到输入框。
- 顶部栏：知识库、技能、MCP、任务状态机、刷新和工作台收起/展开按钮。
- 右侧面板（可折叠）：方案预览、采集设备、运行任务、反馈回归、诊断、模型管理、部署验收和审计。
- 技能管理：点击顶部「技能」可查看内置技能、新增/编辑/删除全局或项目技能，并查看完整 Markdown 规范。
- 规划 / 执行模式：规划模式只读，写操作会被拒绝；切到执行模式才能采集、推理、改方案和部署，高风险操作仍然要人工审批。
- 审批与问答：工具调用需要确认或智能体发起澄清时会弹框；超时没响应的话，确认框按拒绝处理，问答按默认选项处理。

## HTTP API 概览

服务跑起来后访问 `/openapi.json` 可以拿到完整的 OpenAPI 定义。主要接口按分组列在下面：

| 分组 | 路径前缀 / 端点 |
| --- | --- |
| 对话与交互 | `POST /api/chat`（SSE）、`POST /api/confirm`、`POST /api/answer`、`GET /api/history`、`GET/POST /api/phase` |
| 项目与需求 | `/api/projects`、`/api/projects/switch`、`/api/projects/{pid}`、`/api/projects/{pid}/requirements`、`/api/projects/{pid}/memory`、`/api/projects/{pid}/files` |
| 方案与执行 | `/api/solutions`、`/api/solutions/{sid}/*`（versions/diff/rollback/preview/export）、`/api/projects/{pid}/solutions-compare`、`/api/projects/{pid}/runs`、`/api/runs/{run_id}`、`/api/projects/{pid}/vision/run`、`/api/jobs*` |
| 相机与采集 | `/api/cameras`、`/api/cameras/{id}/status`、`/api/cameras/{id}/capture`、`/api/projects/{pid}/acquisitions`、`/api/acquisitions/{id}` |
| PLC 与设备 | `/api/plcs`、`/api/plcs/{id}/status`、`/api/plcs/{id}/cycle`、`/api/projects/{pid}/cycles`、`/api/devices/snapshots`、`/api/devices/snapshot`、`/api/devices/restore` |
| 模型与设置 | `GET/POST/DELETE /api/models`、`GET/POST /api/settings` |
| 知识库 | `GET/POST/DELETE /api/knowledge`、`POST /api/knowledge/search` |
| 技能 | `GET/POST/DELETE /api/skills`、`GET /api/skills/{name}` |
| 质量与交付 | `/api/projects/{pid}/feedback`、`/api/projects/{pid}/regression`、`/api/runs/{run_id}/regression-eval`、`/api/projects/{pid}/diagnostics`、`/api/diagnostics/{id}`、`/api/projects/{pid}/deployments*`、`/api/deployments/{id}/verify|accept` |
| 平台与治理 | `/api/mcp*`、`/api/sessions*`、`/api/audit`、`/api/usage`、`/api/health`、`/api/info`、`/api/state`、`/api/auth/login`、`/api/auth/logout` |

补充说明：

- `POST /api/chat` 的 `images` 字段接收 data URL 数组，最多 8 张；
- 通过 REST 触发采集、恢复设备时需要带 `confirm: true`；
- `/api/info` 返回当前模型、模型是否支持多模态、规划/执行阶段和可用模型列表。

## 数据目录

```text
<data>/
├── projects/<pid>/
│   ├── project.json / memory.md
│   ├── workspace/                 # 工作区文件；采集样图位于 workspace/captures/<acq_id>/
│   ├── sessions/                  # 会话快照
│   ├── runs/                      # RunRecord 证据记录
│   ├── solutions/<sid>/           # 方案版本与制品
│   ├── knowledge/                 # 项目级知识库文档
│   ├── skills/                    # 项目级自定义技能（Markdown SOP）
│   └── traces/                    # 项目事件追踪
├── devices/                       # cameras.json / plcs.json
├── models/                        # models.json 与各模型权重
├── RAG/                           # 全局知识库文档
├── skills/                        # 全局自定义技能（Markdown SOP）
├── jobs/                          # 后台任务持久化
├── mcp/                           # MCP 服务配置（密钥引用不落明文）
├── agent/                         # 计量与审计数据库、日志
├── llm_settings.json              # LLM provider/model/base_url
└── llm_api_keys.json              # 运行期 API Key（敏感，已 gitignore）
```

`data/`、`logs/`、`api_key.json`、`docs/`、`frontend/dist/` 和 `node_modules/` 默认不进版本控制。

## 安全

- 判定和报告只读 `RunRecord`，工具参数里不暴露可伪造的结果字段。
- 高风险工具默认拒绝：没配审批回调、审批被拒或超时，一律按拒绝处理并写审计。
- 工作区的读写、文件预览和删除都限制在对应项目的工作区目录内。
- API Key 不回显；凭据文件和数据库文件不能通过工作区接口读取。
- 开启认证后，项目、方案、执行记录、会话、任务和审计按用户隔离。
- 规划阶段只放行只读工具，写操作直接拒绝。
- 关键操作会记 trace、审计和计量，可以导出诊断证据包。

## 开发与测试

```bash
# 运行测试
python -m pytest -q

# 前端类型检查与构建
cd frontend && npm run build

# 前端代码检查 / 单元测试 / 端到端测试（可选）
cd frontend && npm run lint
cd frontend && npm run test
cd frontend && npm run test:e2e
```

几条约定：

- `engine/` 保持领域无关，工业视觉的业务实现都放在 `industrial/`；
- 视觉判定一律以 `RunRecord` 为准，不允许模型伪造执行结果；
- 导出脚本的入口叫 `run_inspect.py`，避免和标准库 `inspect` 重名；
- 新增写操作或设备操作要走审批并接入审计。

## 许可证

本项目采用 [Apache License 2.0](LICENSE) 许可，Copyright 2026 Zhang Fei。

基础框架来自 [philexohf/luna-agent](https://github.com/philexohf/luna-agent)，工业视觉的应用层、设备适配、质量回归和工作台是在它之上新增的。本项目与上游分开维护，上游的版权和 Apache-2.0 许可声明继续适用。

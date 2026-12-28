![Luna Agent IVA](assets/luna_agent.jpg)

# Luna Agent IVA · 露娜工业智能体

面向工业视觉检测的对话式工作台。你可以和露娜一起定义缺陷、设计检测方案、接入相机和 PLC，再用同一批样本验证改动是否减少了误检和漏检。

**v0.1.0** · Python 3.10+ · React 18 · [Apache-2.0](LICENSE)

[快速开始](#快速开始) · [模拟检测](#跑通第一次模拟检测) · [工作台](#用工作台调试方案) · [设备接入](#接入模型与设备) · [开发与测试](#开发与测试)

## 从一张误判图开始

> 这张端子图被判成 NG，但质检员确认是反光。帮我对比上一版，看看调高阈值会不会漏掉划痕。

| 要解决的问题 | 在 IVA 中怎么做 |
| --- | --- |
| 当时为什么判为 NG？ | 按样本路径和 `run_id` 找到检测记录，核对模型、参数、分数和叠加图。 |
| 如何保留这次纠正？ | 建立反馈工单，确认真值后将反光样本和真实划痕样本加入回归集。 |
| 新阈值是否更好？ | 保存候选版本，在相同样本和标注上复测，同时比较误检、漏检和匹配数量。 |
| 哪个版本可以交付？ | 关联方案版本与验证记录，预检目标环境、生成离线包，在目标机自检并记录验收结果。 |

大模型负责理解需求、调用工具和解释结果。视觉模型执行检测，结果写入 `RunRecord`。对话中的目视判断、模拟试跑和现场验收各有不同的证据要求。

## 快速开始

在仓库根目录操作。建议使用独立的 Python 3.10+ 虚拟环境或 Conda 环境。只跑模拟检测无需 Node.js、GPU、相机、PLC 或大模型 API Key。

### 1. 安装并自检

```bash
python -m pip install -r requirements.txt
python cli.py doctor
```

安装内容包括服务端、视觉和开发依赖。自检中 `mcp: false` 表示未安装可选的 MCP 客户端，首次启动前 `data_dir_exists: false` 也属正常。

`doctor` 的 `render` 字段报告实际 PNG 绘图自检结果和所用解释器。默认先检查当前 Python，Windows 下失败时再检查 Conda 提供的 `CONDA_PYTHON_EXE`。可通过 `LUNA_RENDER_PYTHON` 指定唯一可信解释器的绝对路径。自检仅运行内置示例，用户绘图代码只执行一次。切换环境后请重启服务。

### 2. 构建 React 工作台（可选）

需要完整工作台时准备 Node.js 和 npm，建议使用 Node.js 22.12+。首次使用或修改前端后执行：

```bash
cd frontend
npm install
npm run build
cd ..
```

### 3. 启动服务

```bash
python industrial_server.py --host 127.0.0.1 --port 8000 --data-dir data
```

打开 [工作台](http://127.0.0.1:8000/) 或检查 [服务状态](http://127.0.0.1:8000/api/health)。服务从 `frontend/dist/` 托管前端；如果未构建前端，访问根路径会提示先在 `frontend` 目录执行 `npm install && npm run build`。默认阶段为执行，可在启动命令后加 `--phase plan` 进入规划阶段。

### 可选的本地模型与混合推理

工作台可以连接实现 OpenAI Chat Completions 流式协议的本地服务。自行选择服务、模型和硬件。默认沿用原主模型，无需安装额外推理引擎。启用前设置以下环境变量，重启工作台服务后生效。

| 变量 | 作用 |
| --- | --- |
| `LUNA_EDGE_MODE` | `off` 为默认值。`local` 将对话和摘要交给本地模型。`hybrid` 保留原主模型，本地处理摘要和辅助分析。 |
| `LUNA_EDGE_URL` | 启用后必填。使用回环地址，例如 `http://127.0.0.1:11434/v1`。 |
| `LUNA_EDGE_MODEL` | 启用后必填。填写本地服务实际提供的模型 ID。 |
| `LUNA_EDGE_CONTEXT` | 本地主对话的上下文预算，默认 4096，按实际模型配置。 |
| `LUNA_EDGE_TOOLS` | 本地模式默认纯文本。仅当服务和模型都支持流式工具调用时设为 `1`。 |
| `LUNA_EDGE_WORKERS` | 每个工作台进程共享的本地并发数，默认 2，可设 1 至 16。前台对话优先排队。 |
| `LUNA_EDGE_TIMEOUT` | 本地请求超时秒数，默认 90，最大 600。取消在排队和流式读取间检查，阻塞读取需等待响应或超时。 |

混合模式下主模型可申请调用 `parallel_review`。经确认后，本地模型分别处理 1 至 8 条文本任务，按顺序返回结果。子任务没有独立的文件访问或工具权限。可在 `GET /api/edge/metrics` 查看当前用户最近的请求耗时和状态，不含对话正文。

本地请求失败时不会转发给其他模型。混合模式的主模型可以看到输入、摘要和子任务结果，处理敏感数据时应核对主模型所在位置。本地模式只约束模型调用，其他工具和网络连接需分别管理。请使用可信的本地服务，客户端使用独立占位凭据，禁用环境代理和 HTTP 重定向。

## 跑通第一次模拟检测

保持服务运行，在同一 Python 环境中打开另一个终端，运行 `python` 后粘贴以下代码，最后输入空行。示例使用**全新数据目录的默认模拟设备**。已有现场配置时，请先用独立的空目录启动服务，例如将上面的 `--data-dir data` 改为 `--data-dir data/demo`。

```python
import httpx

with httpx.Client(base_url="http://127.0.0.1:8000", timeout=30, trust_env=False) as api:
    project = api.post("/api/projects", json={"name": "IVA Demo"}).raise_for_status()
    pid = project.json()["project"]["id"]
    response = api.post("/api/plcs/sim-plc-01/cycle", json={
        "project_id": pid,
        "camera_id": "sim-camera-01",
        "model_id": "builtin-anomaly-v1",
        "cycles": 2,
        "auto_reject": False,
        "confirm": True,
    }).raise_for_status()
    for cycle in response.json()["cycles"]:
        print(cycle["cycle_id"], cycle["run_id"], cycle["verdict"])
```

每次执行会创建一个项目。首次运行时，默认模拟相机的两次检测应依次输出 `OK`、`NG`，每行包含一个周期 ID 和一个运行 ID。可通过 `GET /api/runs/{run_id}` 查看检测记录。

示例验证了触发、采集、推理、模拟信号回写和记录保存。`confirm: True` 明确授权本次周期，`auto_reject: False` 关闭自动剔除。**不要直接把示例中的设备 ID 替换成产线设备。** 模拟结果不能用于估算实际检出率或产线节拍。

## 用工作台调试方案

在工作台「设置」中配置对话模型、Base URL 和 API Key。也可以通过环境变量（如 `DEEPSEEK_API_KEY`）或项目根目录的 `api_key.json`（如 `{"deepseek": "your-api-key"}`）提供密钥。

预设包括 DeepSeek、Kimi、通义千问、智谱 GLM、MiniMax、OpenAI、火山方舟和本地 Ollama。对话看图需要模型本身支持图片输入。图片与附件合计单次最多 8 个，单个不超过 20 MB。

输入栏 `+` 用于选择图片：选图即上传为项目附件（单张不超过 20 MB，与附件合计单次最多 8 个），发送时以 `attachments` 引用随消息交给模型识别，会话历史只保存图片引用、不存 base64；回形针按钮用于上传 PDF、Word、CSV、TXT、Markdown 等文档和图片附件（单个不超过 20 MB），文本类附件上传后自动抽取文本并注入对话，完整内容可由 `read_upload` 读取。已上传附件可在右侧工作台「附件」中查看、下载、删除，或点「引用到对话」加入输入栏随下一条消息发送。需要画流程图/图表时优先使用沙箱工具 `render_plot`，成果保存到项目 `drawings/`；精确计算和数值验算可用 `math_calc`、`run_python_code`。

### 附件、绘图与计算工具

| 工具 / 入口 | 用途 | 说明 |
| --- | --- | --- |
| 输入栏 `+` 按钮 | 选择图片并直接发送给模型识别 | 选图即上传为项目附件（每张不超过 20 MB，与附件合计最多 8 个），随消息引用发送，输入栏显示缩略图 |
| 输入栏回形针按钮 | 上传 PDF / Word / CSV / TXT / Markdown 文档和图片附件 | 单个不超过 20 MB，单次最多 8 个，自动抽取文本并注入对话；右侧工作台「附件」可统一查看、引用到对话 |
| `read_upload` | 读取已上传附件的完整文本 | 对话中的 `[附件 xxx]` 标记提供 `file_id` |
| `render_plot` | 生成流程图、架构图、示意图和图表 | matplotlib/cv2 沙箱执行，结果保存到项目 `workspace/drawings/` 并返回图片链接 |
| `read_project_file` | 读取工作区文本、PDF、Word `.docx` | 自动抽取 PDF/Word 文本，最长返回 50,000 字符；拒绝凭据与数据库文件 |
| `math_calc` / `run_python_code` | sympy 符号计算与 Python 数值验算 | AST 沙箱执行，禁止文件读写、网络、子进程和动态执行 |

侧栏工作区文件支持图片、PDF（内嵌预览）以及文本 / Word / CSV（抽取文本）预览。附件内容会进入模型上下文，敏感文档请先脱敏；凭据与数据库文件会被拒绝读取。

1. **建立项目。** 在左侧填写工件、缺陷、判定口径和节拍。项目记忆、文件和会话随项目切换。
2. **规划方案。** 在中间对话区描述需求，让露娜列出影响选型的缺项。规划阶段以查询和建议为主，可经确认保存候选草稿。实际采集、推理和应用方案需切换到执行阶段。
3. **验证改动。** 在右侧查看设备、方案版本和运行任务。后台任务的 `job_id` 用于查进度，任务成功后再用 `run_id` 核对结果。需要时对比版本差异或回滚。
4. **处理反馈。** 用完整相对路径定位样本，避免不同目录的同名图片混淆。无真值时只能报告预测分布，NG 占比不能当作漏检率。评估前检查无效标签、未匹配样本和回归集覆盖范围。
5. **准备交付。** 在诊断、部署和审计面板核对运行记录，检查目标机与模型兼容性，生成部署包。打包成功、目标机自检通过和现场验收通过应分别记录。

### 可以直接问露娜

- “连接器端子要检缺件和弯折，节拍 500 ms。先列出试拍前必须确认的条件，暂时不要操作设备。”
- “对比这两版方案，指出哪些参数变了，哪些结论还需要补样验证。”
- “PLC 有触发但没收到结果。先查最近一次周期、采集记录和推理状态，不要重发信号。”

### 补充项目知识

| 入口 | 用途 |
| --- | --- |
| [技能](industrial/prompts/skills/) | 内置需求澄清、方案设计、采集排障、YOLO 评估与阈值、部署验收、绘图与示意图六类 SOP。支持全局和项目级技能。 |
| 知识库 | 检索工艺标准、设备手册和判定依据。默认使用 BM25，可通过 `LUNA_RAG_MODEL` 指定向量检索模型。 |
| MCP | 注册外部服务工具。安装客户端后配置服务，外部调用按工具权限审批。只读 MCP 工具仅在同一会话、同一配置、同一工具和完全相同参数下复用批准。 |

### 追溯原图与评估质量

打开工作台的执行记录详情，选择「评估回归集」，或输入工作区相对路径（如 `labels.json`）后选择「按真值评估」。真值文件示例：

```json
{"images/ok.png": "OK", "images/ng.png": "NG"}
```

- 以 NG 为正类。覆盖率为匹配数除以真值条数，准确率只统计已匹配样本。误检率为 FP / (FP + TN)，漏检率为 FN / (FN + TP)。分母为零时显示「—」。
- 真值文件按路径匹配，建议使用完整相对路径。回归集另校验图片哈希，同名换图或旧条目缺少哈希时计入未匹配，需核实后重新加入回归集。
- 展开历史评估可查看误判明细。相同运行、来源和真值重复评估复用原记录，修改标签后重新评估会保留两份快照。通过 `GET /api/runs/{run_id}/evaluations` 可读取真值、样本清单和指标。
- 新采集和推理的原图按项目归档。工作区替换或删除原图后仍可查看历史缩略图和生成叠加图。旧运行只在工作区原图哈希匹配时展示。部署验证仍检查当前工作区。

### 本地模型训练

打开「方案 → 模型训练」，输入项目工作区中的 JSON 清单路径。先把图片放入同一工作区。

刷新页面或重新打开训练面板后，可以继续查看当前项目的活动训练任务。进度查询暂时失败时，工作台会重试查询。重复提交同一用户、项目、数据集、后端和轮次的活动训练会返回原任务 ID。参数实验还会核对方案版本、样本、模型和候选参数。

排队任务可以直接取消。运行中的任务需等当前步骤响应取消请求，进入最终保存阶段后不再接受取消。服务重启后，未结束的任务会在「运行与任务」中标记为失败并注明中断原因。请先核对已有结果再决定是否重跑，系统不会自动重启训练。

在当前 Python 环境中运行 `python -m pip install -e ".[training]"` 安装分类训练依赖。检测和分割使用 `python -m pip install -e ".[training,yolo]"`。请按目标机器选择兼容的 PyTorch 和 torchvision。

| 可选环境变量 | 用途 |
| --- | --- |
| `LUNA_TRAIN_DEVICE` | 默认 `auto`，有 CUDA 时优先使用，否则用 CPU。也可指定 `cpu`、`cuda` 或 `cuda:0` 等设备。 |
| `LUNA_CHECKPOINT_DIR` | 直接存放预训练权重的目录。未设置时使用 Torch Hub 的 `checkpoints` 子目录。MobileNet 需要 `mobilenet_v3_large-8738ca79.pth`，训练不会自动下载。 |
| `YOLO_CONFIG_DIR` | 如需指定 Ultralytics 配置位置，可设置为可写目录，默认由 Ultralytics 管理。 |
| `LUNA_TEST_YOLO_WEIGHTS` | 仅集成测试使用，指向可信的 YOLO 检测权重。可用 `LUNA_TEST_YOLO_SHA256` 指定校验值。未提供权重时跳过相关测试。 |

环境变量需在启动进程前设置。[双人标注实验指南](scripts/README.md) 提供合成数据、ZIP 格式和独立验证命令。工作台使用下方的 JSON 清单，无需实验配置。

| 后端 | 默认轮次 | 选择依据 |
| --- | ---: | --- |
| `probe` | 1 | 冻结 MobileNetV3，比较整图和可选的局部分类 |
| `finetune` | 8 | 逐步解冻最后 3、7 个特征模块，按验证集准确率与召回率的较小值选轮次 |
| `detect` | 20 | YOLOv8n 单类检测，320 输入，按验证集框 AP50 选轮次 |
| `segment` | 12 | YOLOv8n-seg 单类实例分割，640 输入，按验证集掩膜 AP50 选轮次 |

检测与分割从随机权重开始。所有集合的 NG 样本都要提供 `polygons`，例如 `"polygons":[[[0.1,0.2],[0.7,0.2],[0.4,0.8]]]`。每个多边形代表一个目标，每个点按原图宽高归一化，检测框由多边形外接矩形生成。OK 不应提供目标。位置标注用于训练监督和评估，推理时不作为输入。图像级准确率不能代替框或掩膜 AP50。

下面是清单格式示例，仅用于说明字段。实际使用时请提供足够多的独立样本。

```json
{
  "name": "外观检测 A",
  "samples": [
    {"file":"images/a.png","label":"OK","split":"train","group":"A"},
    {"file":"images/b.png","label":"NG","split":"train","group":"B","roi":[0.2,0.1,0.6,0.5]},
    {"file":"images/c.png","label":"OK","split":"val","group":"C"},
    {"file":"images/d.png","label":"NG","split":"val","group":"D"},
    {"file":"images/e.png","label":"OK","split":"test","group":"E"},
    {"file":"images/f.png","label":"NG","split":"test","group":"F"}
  ]
}
```

- 同一工件或受试者使用相同的匿名 `group`。分组不可跨集合，完全相同的图片不可重复。每个集合都需有 OK 和 NG。也可以用归档的 `sample_id` 替代 `file`。
- 只有训练集 NG 样本能提供可选的 `roi`，按左、上、右、下填写相对图片宽高的坐标。提供区域时同时训练整图及局部候选，缺少区域的训练正例只参与整图训练。验证与推理使用固定滑窗，无需人工输入病灶位置。
- 确认导入会归档原图并保存数据集版本。选择后端并确认后，后台按验证集选择模型和阈值。测试集只用于复核入选模型，重复使用同一测试集会影响评估独立性。
- 确认注册后在当前项目的「模型推理」中选择模型，参数 `{}` 使用训练阈值，也可指定 `{"threshold":0.5}`。项目模型目前支持本机推理，未接入离线部署打包。
- 智能体工具为 `dataset_import`、`training_start`、`training_list`、`training_register`。对应接口为 `GET /api/projects/{pid}/training` 和同路径下的 `POST /import`、`POST /start`、`POST /register`，写操作分别传入 `manifest`、`dataset_id`、`training_id` 和 `confirm: true`。`/start` 可选 `backend` 和 `epochs`，默认 `probe`，除线性分类外支持 1 至 100 轮。

### 自动调参与多组参数实验

在「方案」中选定方案，打开「参数实验」。先把有可靠标注的 OK、NG 样本加入回归集，确保工作区图片仍与标注时一致。一次实验支持 1 至 500 张图。

打开面板会先检查当前版本、模型、需求和回归样本。相同图片的标注冲突会阻止实验，同标注重复图片会提示可能重复计数。「可试跑」仅表示输入可用。若已有可核验的完整回归记录，可展开查看每张误判图的预期和实际结果，以及与可比旧版本的差异。

实验完成后，展开候选行查看相对本次基线修复和新增的误判。例如，候选少漏检了一张图，也可能把原本正确的另一张图判错。采用前请检查新增误判是否涉及关键缺陷。

1. 留空时自动生成候选。内置模型分别调整最小面积、暗阈值和亮阈值，YOLO 分别调整置信度与 IoU 阈值。也可填写最多 8 组参数补丁，例如 `[{"min_area":8},{"min_area":32,"dark_threshold":55}]`。每组独立叠加在当前版本上，重复配置只跑一次。
2. 确认后，后台先跑当前版本，再按顺序试跑候选。每组使用同一模型和回归集，保存运行与评估快照。可查看进度或取消任务。列表展示最近 20 次完成的实验，失败或取消的任务不参与推荐。
3. 结果按漏检数、误检数、改动参数个数和原始顺序排名。只有 OK、NG 两类样本都存在，两项错误数均未增加且至少一项减少时，才推荐满足条件的最高排名候选。排名第一的候选也可能因另一项指标退步而不获推荐。
4. 点击「采用推荐参数」并确认，系统复核方案版本、模型哈希、图片、标注和评估快照，再生成新版本。此操作不会直接部署。用新版本重新试跑完整回归集，并用未参与调参的独立样本复核，避免高估效果。

#### 从误判诊断到复测

1. 选择「仅复测当前版本」，确认后只跑一次完整回归集。完成后面板自动刷新。已有当前版本的可核验记录时可以直接查看。
2. 有错误时，查看「按图片内容去重后的误判分布」。漏检率以 NG 图片数为分母，误检率以 OK 图片数为分母。缺少该类样本时显示「无法计算」。诊断按文件内容哈希去重，实验排名、历史误判明细和部署检查仍按样本路径计数。请在正式评测前清除重复样本。
3. 每类错误最多展示得分最低和最高的两张图，以及一张同标注的判对图。点击文件名可看原图。灰度统计来自运行快照，预测类型按含有该类型的误判图片数计数，同一图片可以包含多种类型。得分两端的样本仅用于排查，无法代表整个批次。
4. 点击「确认实验计划…」查看单参数候选。内置模型会结合越界像素、预测框和整图得分，判断优先检验哪些阈值。YOLO 按漏检或误检方向调整置信度。每组只改变一个参数，确认后才运行。也可以继续使用下方的自定义实验。
5. 采用推荐后，在新版本上再次选择「仅复测当前版本」，对照旧版本的修复和新增错误。若效果不稳定，先复核标注和采集条件，再考虑补样训练。复测不会自动部署或启动训练。

接口通过 `review.diagnosis` 返回分组、建议和候选。可将 `patches` 作为 `candidates` 提交。只复测时传 `baseline_only: true` 并省略 `candidates`。两种操作都应带上最新 `review.context_id`。

#### 保存和复用项目检测经验

在「方案预览 → 参数实验」中，新版本完成复测后，查看「项目检测经验」。只有同一模型和权重在同一回归集上的两个可比版本、且参数发生变化时，才会生成经验预览。点击「保存本次复测经验」并确认，保存版本、两次运行与评估标识、样本数、参数差异、门禁结果，以及修复和新增误判数。重复确认同一条记录不会产生副本。

- **如何匹配**　每次运行记录工件、缺陷类型、判定口径、相机和光照设置的摘要。请在项目需求中如实填写，光照可用 `lighting` 描述。系统只比较已填写的配置，无法自动感知现场变化。旧运行缺少摘要时，需在相同条件下重新取得两个版本的结果。
- **哪些经验能试跑**　同项目，工件与缺陷类型已填写，工况、模型权重和起始参数匹配。历史回归集须同时包含 OK 和 NG、无重复，至少一项错误数减少且另一项不增加，通过质量门禁且没有新增误判。退化、无改善、误检漏检此消彼长等记录也可保存，用于复盘。
- **如何复用**　其他方案打开参数实验时，优先显示可复验的记录，最多展示 5 条。回归集变化会单独标记。点击「在当前回归集对照试跑」并确认，系统在当前样本上重跑基线和一组历史参数。新实验保留来源经验 ID。试跑不会直接修改方案，采用参数仍需另行确认。
- **存储范围**　记录保存在项目目录的 `experiences/` 下，评估快照保存在 `evaluations/` 下。经验记录不复制图片，也不写入自由文本记忆。缺失或校验失败的证据会被跳过。回归集上的改善不能替代独立样本验收。

在对话中可以问露娜“之前哪次调整减少了漏检？在现在这批样本上能否复验？”露娜通过 `experiment_list` 读取 `review.experiences` 和 `review.experience_preview`。确认后调用 `experience_save` 保存预览，或使用 `experiment_start` 携带历史 `experience_id` 和当前 `context_id` 发起对照，不同时传入其他候选。

#### 看图复核误检和漏检

在「参数实验」展开「查看当前误判和版本变化」，点击「看图复核」查看运行时保存的样本。展开候选行并点击修复或新增误判的文件名，可并排查看基线和候选对同一张图的判定。只有两次运行的样本哈希一致时才展示对比。复核不会重新推理或修改标注。

- 关闭「显示预测框」可查看原图。最多展示得分最高的 20 个预测框，坐标依次是左上角 x、y、宽、高，单位为像素。图片含非默认方向标记时只列坐标，避免叠加错位。
- 漏检没有预测框时，需人工核对缺陷位置。候选框也需要对照人工标注，不能仅凭整图判定正确就认定缺陷定位正确。
- 露娜通过 `vision_inspect_sample` 读取指定 `run_id` 和 `file` 的灰度统计、参数、判定和预测框。该工具不向对话模型发送原图。灰度统计基于完整原图，可能与推理时缩放后的输入有差异。

使用支持图片输入的模型（如 `deepseek-v4.1`）时，点击「附图到聊天框，请露娜复核」生成可编辑草稿。发送前请检查图片中的敏感信息。点击发送后，当前模型将收到一张未绘制预测框的原尺寸 PNG 和检测摘要。图片在浏览器中重新编码，不携带原文件的 EXIF 信息。已有草稿不会被覆盖。图片超过聊天大小限制或含非默认方向标记时，请自行裁剪或校正后附图。

#### 对话操作

对话中可请求露娜先用 `experiment_list` 查看预检报告，确认后用 `experiment_start` 携带 `review.context_id` 启动实验。若预检后方案、模型或回归集变化，需要刷新并重新确认。凭 `job_id` 调用 `job_status`，完成后用 `experiment_list` 查看详情。明确确认推荐项后再调用 `experiment_adopt`。试跑和采用分别审批。

### 对比方案版本并检查部署质量

在部署面板选择交付方案，点击「环境与质量检查」。工作台并排显示基线版和当前版的准确率、召回率、误检数和漏检数。展开误判明细可查看新增与修复的样本路径。

1. 将已核实的 OK、NG 样本加入项目回归集。用包含全部回归路径的图片列表分别试跑两个版本。每个版本需要一条完整的成功运行记录，模型、参数和工作区原图必须与记录一致。
2. 预检按当前回归集重新计算两版指标，不写入评估历史。默认 v1 只检查绝对上限，v2 起与上一版比较。两版必须覆盖相同的全部回归样本，多余图片不参与计分。默认误检和漏检上限均为 0。
3. 如需指定较早的基线或调整上限，在方案的 `spec` 中设置以下字段。示例适用于 v2 及以后版本，上限单位为图片张数。即使在上限以内，任一错误计数高于基线仍会阻止打包。

```json
{"quality_gate": {"baseline_version": 1, "max_fp": 2, "max_fn": 0}}
```

4. 打包会重新检查，并将评估快照保存在项目内，将评估 ID、真值哈希、运行 ID、指标及误判变化写入部署清单。验收复核原运行、快照和当前回归集。修改真值后需要重新打包。

**兼容规则**　无回归集且方案未声明 `quality_gate` 时，仅提示「质量未评估」，仍可按原流程交付。如需强制要求回归集，在方案中设置 `"quality_gate": {}`。门禁覆盖部署打包和验收，不替代现场验证。

## 接入模型与设备

需要查询公开资料时，在工作台「MCP」中选择「添加联网搜索」并保存。以 `python industrial_server.py` 启动工作台时，若配置已启用 `luna_search`，会自动拉起内置的本地搜索服务，退出时一并停止；外部已启动的实例不会被接管或终止。启动失败不影响其他功能，可在 MCP 面板查看状态。设置 `LUNA_AUTO_START_SEARCH=0` 可关闭自动启动。该服务使用独立的 Tavily 密钥，与对话模型配置分开，详见 [Luna Search MCP 接入指南](luna-search-mcp/README.md)。

| 能力 | 配置与依赖 |
| --- | --- |
| 内置视觉检测 | `builtin-anomaly-v1` 适合样图试跑和流程验证，无需下载权重。 |
| YOLO | 按目标机 CPU 或 CUDA 环境安装 `torch`、`torchvision` 和 `ultralytics`，再到「模型管理」注册可信的 `.pt` 权重。 |
| [相机](industrial/adapters/camera/README.md) | 默认使用模拟相机。UVC 摄像头使用 `webcam` 适配器，需安装 `opencv-python`。 |
| [PLC](industrial/adapters/plc/README.md) | 支持模拟 PLC 与 Modbus TCP，支持线圈 FC01/FC05、保持寄存器 FC03/FC06。 |

```bash
# 仅在使用对应能力时安装
python -m pip install opencv-python
python -m pip install mcp
```

### 现场联调注意事项

- 首次接入先核对设备地址、线圈映射和剔除设置。Modbus 首次读到高电平可触发，此后需轮询到低电平才能再次触发。采集或推理期间的短脉冲可能丢失。
- 接受触发后先清除 `result_ready`。检测成功后先写 `reject`，再置位 `result_ready`。当前协议没有 ACK，通信中断时先核对设备状态，避免重复动作。
- 缺帧、无效判定和取消的任务不能作为 OK 放行依据。现场需独立处理超时、报警和联锁。
- Modbus 快照默认不回写信号，仅允许通过 `settings.restore_registers` 指定可恢复的配置寄存器。快照无法撤销已经发生的物理动作。

## 命令行与 API

```bash
python cli.py projects --data-dir data --create "连接器端子"
python cli.py projects --data-dir data
```

配置对话模型后，将下方的 `PROJECT_ID` 替换为上一步返回的项目 ID。终端对话默认拒绝需要审批的操作，`interactive` 会逐次询问。

```bash
python cli.py chat --data-dir data --project-id PROJECT_ID --message "评估需求完整性" --confirm interactive
```

完整接口见本地 [OpenAPI 定义](http://127.0.0.1:8000/openapi.json)。下表列出常用入口。

| 任务 | 接口 |
| --- | --- |
| 状态与对话 | `GET /api/info`、`POST /api/chat`（SSE）、`POST /api/confirm`、`POST /api/answer` |
| 项目与方案 | `/api/projects`、`/api/projects/{pid}/requirements`、`/api/solutions` |
| 采集与周期 | `/api/cameras`、`/api/plcs`、`/api/projects/{pid}/cycles` |
| 附件与工作区文件 | `POST/GET/DELETE /api/projects/{pid}/uploads`、`GET/DELETE /api/projects/{pid}/files/{rel}`、`GET /api/projects/{pid}/files/{rel}?extract=1`；`POST /api/chat` 支持 `attachments` |
| 推理与追溯 | `POST /api/projects/{pid}/vision/run`、`GET /api/runs/{run_id}` |
| 参数实验 | `GET /api/solutions/{sid}/experiments` 查看预检报告与历史，`POST` 同一路径启动，`POST /api/solutions/{sid}/experiments/{eid}/adopt` 采用推荐。两个写操作均要求 `confirm: true` |
| 项目检测经验 | 预检报告返回经验预览与项目历史。`POST /api/solutions/{sid}/experiences` 携带 `experience_id` 和 `confirm: true` 保存当前预览 |
| 反馈与回归 | `/api/projects/{pid}/feedback`、`/api/projects/{pid}/regression`、`/api/runs/{run_id}/regression-eval` |
| 诊断与交付 | `/api/projects/{pid}/diagnostics`、`/api/projects/{pid}/deployments` |

## 数据与权限

以下路径相对于 `--data-dir`，默认是 `data/`。

| 路径 | 内容 |
| --- | --- |
| `projects/<pid>/` | 项目配置、记忆、工作区（`captures/` 采集图片、`drawings/` 绘图产物、`downloads/` 联网下载文件）、上传附件（`uploads/`）、会话、方案、运行记录、检测周期和追踪记录 |
| `projects/<pid>/samples/` | 样本元数据与按 SHA-256 去重的原图 |
| `projects/<pid>/evaluations/` | 按运行保存的评估快照 |
| `devices/cameras.json`、`devices/plcs.json` | 相机与 PLC 配置 |
| `models/models.json`、`models/<model_id>/` | 视觉模型注册表与权重 |
| `RAG/`、`skills/`、`mcp/` | 全局知识库、技能和外部服务配置 |
| `llm_settings.json`、`llm_api_keys.json` | 对话模型设置与运行时密钥 |

- 归档采用应用层只追加写入，数据盘需支持硬链接（如 NTFS）。删除工作区文件不会删除归档，当前没有自动清理策略，请预留磁盘空间并限制数据目录访问。
- 默认监听本机。多人访问前配置认证和用户隔离，参考 [服务端](industrial/server.py) 的 `build_app` 参数 `auth_password` 和 `auth_users`。
- 工作区文件操作受项目路径限制。敏感工具需要审批，设备 REST 接口需按接口定义显式确认。不要把对话阶段设置当作 REST 访问控制。
- 妥善保管密钥和现场样图。默认的 `data/`、`logs/` 和根目录 `api_key.json` 已被 Git 忽略。使用自定义数据目录时另行检查忽略规则。
- `LUNA_VISION_MODELS` 可补充声明支持图片输入的对话模型名称，用逗号分隔。

## 开发与测试

| 目录 | 职责 |
| --- | --- |
| [engine/](engine/) | 通用智能体循环、上下文、工具、审批、任务、审计与计量 |
| [industrial/](industrial/) | 工业业务服务、设备适配器、视觉推理、[系统提示词](industrial/prompts/system.md) 和 FastAPI 接口 |
| [frontend/](frontend/) | React、Vite 和 Ant Design 工作台，通过 HTTP 和 SSE 连接后端 |
| [tests/](tests/) | 单元测试、集成测试和领域边界检查 |

在仓库根目录运行 Python 测试：

```bash
python -m pytest -q
```

开发前端时保持后端运行在 8000 端口，另开终端执行：

```bash
cd frontend
npm run dev
```

打开 [Vite 开发页面](http://127.0.0.1:5173/)，`/api` 自动代理到后端。在 `frontend/` 下执行 `npm run lint` 检查代码，`npm run build` 完成类型检查与构建。

新增工业功能放在 `industrial/`，保持 `engine/` 领域无关。新增写操作需接入审批和审计。导出脚本沿用 `run_inspect.py`，避免与 Python 标准库 `inspect` 重名。

## 许可证与致谢

Copyright 2026 Zhang Fei。项目采用 [Apache License 2.0](LICENSE)。

基础框架来自 [philexohf/luna-agent](https://github.com/philexohf/luna-agent)。本仓库独立维护工业视觉应用层、设备适配、质量回归与工作台，保留上游版权与许可声明。

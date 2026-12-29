---
name: 绘图与示意图
description: 在聊天中用 Luna Diagram 排版分层架构图，用 Mermaid 绘制流程图、时序图和状态图，或为数据图表和插画生成 PNG
---

# 绘图与示意图

## 分层架构图优先使用 Luna Diagram

直接输出独立闭合的 `luna-diagram` 围栏代码块。只写合法 JSON，不写坐标、SVG、注释或尾逗号。无需打开项目，可在图卡切换深浅色、下载 SVG 和 PNG。

```luna-diagram
{"title":"工业质检架构","layers":[{"nodes":["图像采集","工位信号"]},{"nodes":[{"title":"规则筛查","tone":"amber"},{"title":"模型推理","tone":"violet"}],"note":{"title":"风险","detail":"低置信度转人工","tone":"red"}},{"nodes":[{"title":"质量记录","detail":"归档样本与判定依据"}]}],"feedback":{"from":3,"to":2,"label":"复核反馈"}}
```

- title 为图名（最多 60 字符）。layers 按主链路自上而下排列 1–10 层。同层 nodes 允许 1–4 个并行模块，快慢路径必须同层。相邻层由公共连线连接。需要逐条指定边、独立分支或多回路时改用 Mermaid。
- 模块可以直接写短标题，也可写对象。title 最多 48 字符，detail 可选，最多 160 字符。尽量用短语，长解释放在图外。tone 可选 blue、amber、violet、green、teal、gray、red。
- 每层最多一个 note，格式同模块，用于右侧风险、约束等补充说明。可选 feedback 从下层返回上层，层号从 1 起，label 建议用 12 字符以内的短语，较长的说明会在图下方完整显示。没有反馈时省略。全图不超过 10000 字符。
- 不得为了填满布局虚构模块、连接、风险或指标。

## 普通流程、时序、状态及用户指定 Mermaid 的图

默认直接回复顶层 `mermaid` 围栏代码块，前后留空行并闭合围栏。无需打开项目、调用工具或上传外部服务。用户可在图卡中下载 PNG。不要声称已保存到项目。

- 流程优先自上而下，短链可用 flowchart LR。交互顺序用 sequenceDiagram，状态变化用 stateDiagram-v2。
- 标题、解释、边界条件放图外。每节点只写一个动作或判断，中文标签用双引号包裹。分支在线上标注条件，反馈用虚线。每层尽量不超过四个节点，复杂系统先画总览，再分图展开。
- 使用内置主题。流程节点可加 :::success（通过）、:::review（复核）、:::risk（风险）。不要写 HTML、链接、click、style、classDef、配置指令或外部资源。

示例：质检与复核

```mermaid
flowchart TD
  A["采集图像"] --> B["缺陷检测"]
  B --> C{"置信度达标？"}
  C -->|是| D["记录检测结果"]:::success
  C -->|否| E["人工复核"]:::review
  E --> D
```

## 数据图表、插画或明确要求保存到项目的 PNG

1. 确认当前项目已打开；未打开时先让用户在左侧选择或新建项目，因为图片必须保存到当前项目工作区。
2. 先想清楚画面：主题、版式、配色、文字、元素位置。工业示意图优先清晰；插画可以做得好看一些。
3. 优先调用 `render_plot` 工具：
   - 在 `code` 里写 matplotlib/cv2 绘图代码（`plt`、`np`、`pd`、`cv2` 可直接使用，`image_path` 可读取项目内图片注入 `img`）；工具会自动保存 PNG 到 `drawings/` 并返回 Markdown 图片链接；
   - 用户明确要求将流程图或分层架构图保存到项目时可用内置 `loop_back()`、`layer_stack()` 助手，避免箭头压字；
   - 工具禁止文件读写、网络、子进程和 `savefig`，不要尝试绕过。
4. 如果要做复杂的自定义插画（Pillow 手绘风格，matplotlib 难以表达），再用 `write` 写 `drawings/draw_<name>.py` + `run` 执行：
   - 使用 `Pillow` 和 `numpy`，中文字体从当前环境可用的字体中选择，避免依赖固定系统路径。
   - 输出 PNG 到 `drawings/<name>.png`，然后按项目文件 URL 展示。
5. 确认 PNG 已生成后，在回复中用 Markdown 图片展示，并给出简短说明：
   `![<图片说明>](/api/projects/<project_id>/files/drawings/<name>.png)`
   其中 `project_id` 取自当前项目卡。用户明确要文字图时才用 ASCII。

## 注意事项
- 不要在回复里贴大段 base64 图片数据。
- 不要把文件写到项目工作区之外；不要把真实客户敏感信息画进示意图。
- 只是画图而不是视觉检测方案时，不要强行调用 `vision_run`，也不要伪造检测结论。

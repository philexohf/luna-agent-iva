---
name: 绘图与示意图
description: 根据用户要求生成 PNG 示意图、流程图或插图，并保存到项目工作区供对话展示
---

# 绘图与示意图

## 适用场景
用户说“画一个……”“画个示意图”“生成一张图/插图/流程图”时。不要回复“我只能输出文字/ASCII 图”，你有代码执行和 Pillow/matplotlib 可用。

## 执行步骤
1. 确认当前项目已打开；未打开时先让用户在左侧选择或新建项目，因为图片必须保存到当前项目工作区。
2. 先想清楚画面：主题、版式、配色、文字、元素位置。工业示意图优先清晰；插画可以做得好看一些。
3. 优先调用 `render_plot` 工具：
   - 在 `code` 里写 matplotlib/cv2 绘图代码（`plt`、`np`、`pd`、`cv2` 可直接使用，`image_path` 可读取项目内图片注入 `img`）；工具会自动保存 PNG 到 `drawings/` 并返回 Markdown 图片链接；
   - 画流程图/分层架构图可用内置 `loop_back()`、`layer_stack()` 助手，避免箭头压字；
   - 工具禁止文件读写、网络、子进程和 `savefig`，不要尝试绕过。
4. 如果要做复杂的自定义插画（Pillow 手绘风格，matplotlib 难以表达），再用 `write` 写 `drawings/draw_<name>.py` + `run` 执行：
   - 依赖用 `Pillow`/`numpy`，中文字体优先 `C:/Windows/Fonts/msyhbd.ttc` 或 `msyh.ttc`；
   - 输出 PNG 到 `drawings/<name>.png`，然后按项目文件 URL 展示。
5. 确认 PNG 已生成后，在回复中用 Markdown 图片展示，并给出简短说明：
   `![<图片说明>](/api/projects/<project_id>/files/drawings/<name>.png)`
   其中 `project_id` 取自当前项目卡。用户明确要文字图时才用 ASCII。

## 注意事项
- 不要在回复里贴大段 base64 图片数据。
- 不要把文件写到项目工作区之外；不要把真实客户敏感信息画进示意图。
- 只是画图而不是视觉检测方案时，不要强行调用 `vision_run`，也不要伪造检测结论。

# 工业智能体工作台（React + Vite + AntD 5）

参考 AI4S 前端工程结构（`zustand` 状态 + `useChatStream` SSE + AntD 组件），对接工业智能体 `/api/*` 与 SSE 协议。

## 开发

```bash
npm install
npm run dev      # http://127.0.0.1:5173，/api 代理到 8000
# 另一个终端：
python industrial_server.py --port 8000
```

## 构建

```bash
npm run build    # 产出 dist/，server.py 会自动优先托管 frontend/dist
```

## 页面能力

- 左栏：项目列表/新建/切换、项目 spec 编辑、项目记忆追加、工作区文件预览、会话保存/加载/删除
- 中栏：SSE 对话、Markdown 渲染、工具调用卡片、审批弹窗（展示风险等级与敏感字段）、停止、清空历史
- 右栏 Tabs：
  - 方案与预览：方案新建、预览叠加图与逐图结果、改参数/回滚/Diff/导出
  - 采集与设备：相机状态/采集、PLC 状态/触发闭环、周期记录、设备快照创建/恢复
  - 运行与任务：后台任务进度/取消、RunRecord 列表与详情
  - MCP：服务器新增/编辑/测试/删除
  - 审计：审计记录与用量摘要

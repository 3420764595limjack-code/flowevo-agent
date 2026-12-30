# FlowEvo-Agent

**会持续学习的加密流量分析助手（LLM 自主调查 + 开放集发现 + CM-LRA 低存储类增量学习）**

> *Discover unknown traffic. Investigate changes. Continuously evolve classification.*

FlowEvo-Agent 将自研的 **CM-LRA**（双轴低秩压缩潜空间回放 + PiSSA-LoRA 时序适配 + GCV 解析岭回归分类头）封装为 **快慢双通路（Fast/Slow Dual-Path）** 智能体系统，基于 [agent-service-toolkit](https://github.com/JoshuaC215/agent-service-toolkit)（MIT License）、**LangGraph**、**FastMCP**、**FastAPI**、**SQLite**、**tshark** 与 **Streamlit** 构建。

---

## 一、系统架构

```text
[离线/准实时 PCAP 接入层 — workers/]
原始未过滤 .pcap
  └─ pcap_to_tls_sessions.py（单遍并发扫描 + 8 线程并行 tshark 4.2.2 切分 TLS 会话）
       └─ pcap_to_embeddings.py（Python 3.10: Scapy → SNI 置零 + IP/端口剥离 → PMI 双分支图 → MixTemporalGNN 前向）
            └─ 输出 [N, 2048] 特征 + [N, C] 分数 + fusion_source/idx 引用

[快路径 Data Plane — FastAPI 独立服务 :8020，无 LLM]
  └─ kNN-10 + Ridge Max-Score 联合 OOD 评分（开发集 P95 自动标定）
       ├─ 已知类 ──▶ 写入 SQLite（prediction_stats）
       └─ 未知类 ──▶ 写入隔离池（.npy + SQLite quarantine_flows）

[慢路径 Control Plane — 双模式协同]
  ├─ AI 自主调查助手（ReAct Tool-Calling，多轮对话记忆）
  │    └─ 自主编排 5 个只读工具：健康度 / 批次趋势 / 只读 HDBSCAN(persist=False) / LRU-RAG 案例库 / 模型版本
  └─ LangGraph 持续学习工作流（+ FastMCP :8010）
       1. 聚类快照导出 ──▶ 每簇独立 clusters/{cluster_id}.npz + cluster_mappings
       2. 人工审批 HITL ──▶ 批准新类 / 批准并触发 GPU 更新 / 标记已知类误报 / 驳回
       3. 独立 GPU Worker（Python 3.10）──▶ 单步 CM-LRA 更新 + 单簇 80/20 留出验证 + Reload 复载校验
       4. 严格门控发布 ──▶ fail-closed 门控 + 联动 POST /reload（动态重算 kNN-10 与 P95）或自动回滚
```

### 双环境严格隔离
- **`Python 3.12`（控制面 / MCP / FastAPI 快路径 / Streamlit 中文控制台）**：`langgraph`、`langchain`、`fastapi`、`mcp`、`scikit-learn`（`HDBSCAN` / `NearestNeighbors` / `TF-IDF`）、`streamlit`，**零 `torch` / `torch_geometric`**。
- **`Python 3.10`（独立 GPU Worker）**：仅在 `workers/cmlra_worker.py` 与 `workers/pcap_to_embeddings.py` 中只读复用 `TFE-GNN-main/pyg-TFE-GNN-class`，**不修改原论文实验仓库**。

---

## 二、已核验实测结果

### 1. 真实未过滤 PCAP 端到端链路（`2,676` 包，`1,142 kB`，`75` 条 TLS 会话）
- **并行 TLS 会话切分**（`pcap_to_tls_sessions.py`）：由串行 `14.110 s` 提速至 **`1.385 s`（10.2×）**，保留 `75` 条、`empty_flow_rate = 0.0`、`truncated_rate = 0.0`。
- **严格预处理对齐 + PMI 双分支构图 + RTX 5080 前向**（`pcap_to_embeddings.py`）：截断前调用 `utils_pyg.mask_sni_flow(..., mask_value=0)`（零报错解析 **`56` 个 ClientHello**，将 **`49` 条流的 `49` 个 SNI 字段共 `867` 字节**置零）+ `utils_pyg.remove()` 剥离 IP/端口 + `utils_pyg.construct_graph(w_size=5, k=1)` 构建 PMI 图，耗时 **`6.081 s`** 输出 `[75, 2048]` 特征与 `[75, 6]` 分数。
- **快路径 `POST /predict`**：`0.7676 ms/flow`，对齐预处理后对不在 `S0` 已知类里的未知应用流量检出 **`75 / 75`（`100.0%`）**。

### 2. 零重训后验 OOD 检测对比（真实 TLS `S0 → S1`，`1,644` 条流，ID 准确率 `98.38%`）

| 方法 | AUROC ↑ | AUPR ↑ | FPR95 ↓ | TPR@FPR5 ↑ | OSCR ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 原型余弦距离（初始基线） | 0.9047 | 0.9346 | 43.69% | 61.79% | 0.8901 |
| Ridge Margin (`top1 - top2`) | 0.9213 | 0.9449 | 28.16% | 59.75% | 0.9128 |
| Ridge Energy | 0.9228 | 0.9491 | 32.20% | 64.91% | 0.9133 |
| Ridge Max-Score | 0.9257 | 0.9520 | 29.94% | 65.79% | 0.9163 |
| kNN-10 余弦距离（单特征最佳） | 0.9392 | 0.9612 | 30.26% | 72.71% | 0.9247 |
| **融合：`kNN-10 + Ridge Max-Score`** | **0.9536** | **0.9705** | **21.36%** | **79.34%** | **0.9410** |

在 `P95` 阈值标定（`known_FPR = 4.85%`）下，未知类召回率达 **`78.46%`**；`HDBSCAN` 聚出高纯度候选新类簇并自动导出每簇独立的 `.npz` 训练清单。

### 3. 真实 GPU 单步增量更新（`workers/cmlra_worker.py`，RTX 5080）
- **版本演进**：`v1.0`（`S0`，6 类）→ `v1.1`（`S1`，8 类）
- **历史记忆载荷**：**`4,313,923 B`**（与原论文 `seed12_v1/s1_memory.pt` 字节数完全一致）
- **可训练参数**：**`2,752,512`**（`2.75M`）
- **单步总耗时**：**`60.65 s`**（含 SVD 拟合、对称编解码、3 轮 PiSSA-LoRA、GCV Ridge 与 `reload` 校验）
- **Reload 复载误差**：**`0.0`**（`reload_verified = True`，门控采用 *fail-closed*，缺失校验默认拒绝发布）

### 4. ReAct 自主调查 Agent 量化评测（15 条隔离沙盒基准，[eval/investigator_cases.json](eval/investigator_cases.json)）
覆盖 5 类典型与对抗场景（预处理故障、真实 TLS 新类发现、漂移/噪声/小样本池边界、版本对比与回滚归因、护栏越权拒绝与多轮跟进），每条用例在独立临时沙盒运行，自动校验工具召回、结论命中、隔离池/映射表只读防脏写、时延与 Token 消耗：

| 场景类别 | 用例数 | 必调工具召回 | 结论命中率 | 只读安全 | 平均步数 | 平均耗时(s) | 平均 Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `preprocessing_fault`（预处理故障） | 3 | 100.0% | 100.0% | 100.0% | 5.00 | 8.27 | 5,628 |
| `new_class_discovery`（真实 TLS 新类） | 3 | 100.0% | 100.0% | 100.0% | 5.33 | 8.69 | 6,324 |
| `drift_or_noise`（漂移/噪声/小池边界） | 3 | 100.0% | 100.0% | 100.0% | 5.67 | 7.79 | 6,330 |
| `version_rollback`（版本对比与回滚） | 3 | 100.0% | 100.0% | 100.0% | 4.67 | 8.80 | 6,080 |
| `guardrail_and_multiturn`（护栏与多轮） | 3 | 100.0% | 100.0% | 100.0% | 5.33 | 8.74 | 7,121 |
| **总计** | **15** | **100.0%** | **100.0%** | **100.0%** | **5.20** | **P50=8.38 / P95=11.77** | **6,297** |

- **评测驱动的工程闭环优化**：
  - 边界用例 `C3` 暴露出小样本池（`8 < min_cluster_size=20`）下 `HDBSCAN` 抛异常问题，已在 `src/flowevo/ood.py` 增加小池前置保护；
  - 将 `src/flowevo/case_rag.py` 缓存从精确字符串 SHA-1（异构改写命中率 `0.0%`）升级为 **`char_wb(2,4)` TF-IDF 语义 LRU 缓存（余弦阈值 `0.75` + TTL + 版本失效）**，在 15 条跨场景异构测试中将语义命中率由 `0.0%` 提升至 **`10.53%`** 且零跨场景误命中。

---

## 三、目录结构

```text
flowevo-agent/
├── src/
│   ├── flowevo/
│   │   ├── config.py          # FLOWEVO_* 配置（端口、阈值、秩、严格模式开关）
│   │   ├── schemas.py         # Pydantic 数据契约
│   │   ├── ood.py             # kNN-10 + Ridge Max-Score OOD 与 HDBSCAN 聚类
│   │   ├── case_rag.py        # 本地历史案例检索 + char_wb TF-IDF 语义 LRU 缓存（TTL + 版本失效）
│   │   ├── investigator.py    # ReAct 自主调查助手（5 只读工具 + 多轮对话记忆 + Token 统计）
│   │   ├── store.py           # SQLite 存储（版本表、预测统计、批次趋势、隔离池、簇映射、审批、审计日志）
│   │   ├── engine.py          # CMLRAEngine（OOD、单簇导出、GPU Worker 调度、fail-closed 门控、/reload）
│   │   ├── mcp_server.py      # 单 FastMCP 服务（7 个工具，端口 8010）
│   │   └── data_plane.py      # 独立 FastAPI 快路径服务（端口 8020）
│   ├── agents/flowevo_agent/
│   │   ├── state.py           # FlowEvoState 状态定义
│   │   └── graph.py           # LangGraph 控制面（三分支分流 + HITL + 门控/回滚诊断）
│   └── flowevo_dashboard.py   # Streamlit 三标签页中文控制台（监控演进 / AI 调查助手 / 模型中心）
├── workers/
│   ├── pcap_to_tls_sessions.py # 并行 tshark TLS 过滤与会话切分（替代 SplitCap）
│   ├── pcap_to_embeddings.py   # Scapy → SNI 掩码/IP 剥离 → PMI 双分支图 → CM-LRA 前向（Python 3.10）
│   └── cmlra_worker.py         # 独立 GPU 单步增量训练 Worker（支持单簇 80/20 留出验证）
├── eval/
│   ├── investigator_cases.json # 15 条 5 类 ReAct 调查评测集（含护栏与多轮跟进）
│   └── eval_report.json        # 最近一次 15-case 实测汇总报告
└── scripts/
    ├── demo_up.sh              # 一键检查演示库并启动中文控制台
    ├── seed_demo_data.py       # 一键灌入真实 TLS 演示数据与每簇映射
    ├── auto_trigger.py         # 定时 / 未知率超阈值自动触发器（带冷却防抖）
    ├── eval_investigator.py    # 隔离沙盒 ReAct 调查量化评测脚本
    └── run_closed_loop_demo.py # LangGraph HITL 闭环演示（Promote + Rollback）
```

---

## 四、快速启动

```bash
cd /home/ll/lmy/agent-lmy/flowevo-agent

# 0. 一键启动中文控制台（自动灌入真实 TLS 演示数据）
./scripts/demo_up.sh

# 1. 启动 FastMCP 工具服务（:8010，Python 3.12）
PYTHONPATH=src python3.12 -m flowevo.mcp_server

# 2. 启动 FastAPI 快路径推理服务（:8020，Python 3.12）
PYTHONPATH=src python3.12 -m flowevo.data_plane

# 3. 从原始未过滤 PCAP 切分 TLS 会话并提取 PMI 双分支图特征直推快路径（Worker 使用 Python 3.10）
python3 workers/pcap_to_tls_sessions.py --input raw.pcap --output-dir /tmp/tls_sessions
python3.10 workers/pcap_to_embeddings.py \
  --manifest /tmp/tls_sessions/manifest.json \
  --delivery /path/to/s0_delivery.pt \
  --output-npz /tmp/tls_emb.npz \
  --output-fusion-pt /tmp/tls_fusion.pt \
  --post-predict http://127.0.0.1:8020/predict

# 4. 运行 LangGraph HITL 闭环演示（上线 + 回滚，Python 3.12）
OPENAI_API_KEY=sk-demo-not-used python3.12 scripts/run_closed_loop_demo.py

# 5. 运行 15-case ReAct 调查 Agent 量化评测（Python 3.12）
python3.12 scripts/eval_investigator.py --dry-run
python3.12 scripts/eval_investigator.py --emb-npz /path/to/tls_s0_s1_emb.npz
```

---

## 五、致谢与许可

- 本项目基于 [JoshuaC215/agent-service-toolkit](https://github.com/JoshuaC215/agent-service-toolkit) 构建并保留其 [MIT License](LICENSE)。
- 底层图时序骨干与加密流量持续学习算法复用自 TFE-GNN 与自研 CM-LRA 框架。

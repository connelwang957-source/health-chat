# 杏林大健康 AI 问答系统

![tests](https://img.shields.io/badge/tests-223%20passed-brightgreen)
![python](https://img.shields.io/badge/python-3.11%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

面向健康咨询场景的检索增强问答系统：把**结构化知识图谱**（Neo4j）与**医学文献**（Milvus）
两路召回合起来，由大模型生成回答，再用一次独立的**事实护栏**核查答案是否有据可依。
系统自带对话前端与 HTTP 接口，四种运行模式可按场景切换。

![界面](docs/images/home.png)

## 目录

- [功能特性](#功能特性)
- [问答效果](#问答效果)
- [系统架构](#系统架构)
- [快速开始](#快速开始)
- [四种运行模式](#四种运行模式)
- [接口](#接口)
- [配置](#配置)
- [测试与评测](#测试与评测)
- [项目结构](#项目结构)
- [常见问题](#常见问题)
- [License](#license)

## 功能特性

- **双路召回**：知识图谱（精确关系）+ 文献向量（语义相似），RRF 融合后交给大模型
- **自动选路**：按问题意图与开放程度自动选择「图谱 / 文献 / 双路 / 直接回答」，用户无需指定
- **三层图谱通路**：模板精确查询 → NL2Cypher → 规则兜底链，模型不可用时图谱能力仍在
- **事实护栏**：生成后第二次调用模型，核查关键陈述是否被参考上下文支撑，无依据则提醒
- **来源可追溯**：每条回答标注来源类型（结构化知识 / 医学文献，含文件名与页码）
- **可靠性分级**：`high / partial / low`，配合风险提示，明确"不能替代医生诊断"
- **四种模式**：`hybrid`（默认）、`rag`、`nl2cypher`、`agent`（ReAct 工具调用）
- **短期记忆**：按 `session_id` 记住最近 5 轮，支持「那它有什么症状 / 这个药怎么吃」这类追问；进程内、带 TTL，不落库
- **LangGraph 编排**：默认链路是显式 `StateGraph`（classify → route → collect → generate → guard → retry，条件边换路）；`agent` 模式用预置 ReAct 图
- **自带前端**：单文件对话界面，深浅色主题切换，响应式布局，无需构建
- **可测试**：223 个离线用例（不连 Neo4j / Milvus / LLM），分层边界由 AST 测试固化

## 问答效果

![问答效果](docs/images/answer.png)

## 系统架构

```text
┌──────────────────────────────────────────────────────────┐
│ 接口层   interfaces/   cli.py（命令行）、web.py（FastAPI） │
└────────────────────────────┬─────────────────────────────┘
                             │ 按模式实例化 Agent
┌────────────────────────────▼─────────────────────────────┐
│ 应用层   application/  hybrid / rag / nl2cypher / agent  │
│                        graph_flow.py（LangGraph 状态图）  │
│                        runtime.py（组合根，依赖装配）      │
└────────────────────────────┬─────────────────────────────┘
                             │
┌────────────────────────────▼─────────────────────────────┐
│ 领域层   domain/  rag（向量）、graph（NL2Cypher）、       │
│                   guardrail（事实护栏）、rules（规则）、   │
│                   services（意图/检索/生成/分级）          │
└────────────────────────────┬─────────────────────────────┘
                             │ 端口实现（依赖倒置）
┌────────────────────────────▼─────────────────────────────┐
│ 基础设施 infrastructure/  Neo4j、Milvus、LLM、Redis       │
└──────────────────────────────────────────────────────────┘
```

设计说明见 [docs/技术文档.md](docs/技术文档.md) 与 [docs/DDD架构分析.md](docs/DDD架构分析.md)。

### 编排方式

| 模式 | 编排 |
|---|---|
| `hybrid`（默认） | 自定义 LangGraph `StateGraph`：`classify → route → collect_* → generate → guard → retry`，`route` / `guard` 之后是条件边，状态 `HybridState` 显式声明（`xinglin/application/graph_flow.py`） |
| `agent` | LangGraph 预置 `create_react_agent`，编译为 `CompiledStateGraph`（节点 `agent` / `tools`，ReAct 循环） |
| `rag` / `nl2cypher` | 单路直线流程，直接调用对应 Agent |

### 短期记忆（多轮追问）

- 前端每次请求带 `session_id`（`sessionStorage`，同一标签页内有效）；
- 后端 `xinglin/application/memory.py` 按会话保存最近 **5 轮**（问题 / 答案 / 实体），
  TTL 30 分钟、最多 500 个会话（LRU）；进程内实现，重启即清空；
- 意图分类：规则通道用「追问识别 + 上一轮实体」做指代消解，LLM 通道把最近 3 轮拼进提示词；
- 生成：判定为追问时把上一轮问题一并带给模型，避免它不知道「它」指什么；
- 不传 `session_id` 则退化为无状态问答，行为与之前完全一致；
- 目前接入默认 `hybrid` 链路；`rag` / `nl2cypher` / `agent` 接受该参数但暂不写记忆。

实际效果（同一个 `session_id`）：

```text
用户：感冒有什么症状？
助手：依据结构化知识，感冒可见以下症状：流鼻涕、鼻塞、咽痛……

用户：那它应该吃什么药？        ← 没有出现“感冒”，也能接上
助手：关于「感冒应该吃什么药」，需要先说明几点……
```

换一个 `session_id` 再问同一句，就会回答「缺少明确指代对象」——这正是有/无记忆的区别。

## 快速开始

### 1. 环境要求

| 依赖 | 版本 / 说明 |
|---|---|
| Python | 3.11+（开发与 CI 使用 3.13） |
| Docker | 推荐，用于一键拉起 Neo4j + Milvus + Redis（不装也能用降级模式） |
| 大模型 Key | DeepSeek（OpenAI 兼容），用于生成与护栏 |

### 2. 安装依赖

```bash
git clone https://github.com/connelwang957-source/health-chat.git xinglin_plus
cd xinglin_plus

python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

> 可选：`sentence-transformers` 会带默认 CUDA 版 torch（体积大）。只用 CPU 时先装
> `pip install torch --index-url https://download.pytorch.org/whl/cpu` 再装 requirements，
> 体积可小很多。

### 3. 启动依赖服务

```bash
docker compose -f deploy/docker-compose.yml up -d
```

默认端口：Neo4j `7687/7474`、Milvus `19530`、Redis `6379`。
端口冲突时可用环境变量覆盖（见 `deploy/docker-compose.yml` 顶部注释）。

> 没有 Docker：可自备 Neo4j 实例，并用 `MILVUS_LOCAL_PATH` 指向本地文件改走嵌入式 Milvus Lite
> （见 `.env.example` 注释），其余用法不变。

### 4. 配置环境变量

```bash
cp .env.example .env          # Windows: copy .env.example .env
```

编辑 `.env`，至少填一项：

```ini
# 方式一：写进 .env
LLM_API_KEY=sk-你的密钥

# 方式二：不写 .env，直接设系统环境变量 DEEPSEEK_API_KEY
```

> 社区版 Neo4j 只有一个默认库，`.env` 用 `NEO4J_DATABASE=neo4j`；
> 如果使用已建好 `medical` 库的 Neo4j Desktop / 企业版，改成 `medical`。

### 5. 初始化数据（首次）

`data/` 已包含 8808 条疾病数据与 20 篇医学文献，但 Neo4j / Milvus 里需要先灌入：

```bash
python scripts/bootstrap.py
```

脚本会：等待服务就绪 → 建知识图谱 → 重建文献向量库 → 导出 BM25 语料。
首次运行会下载嵌入模型（约 470MB）并切分 PDF，耗时数分钟。
已有数据会自动跳过，`--force` 可强制重建，`--limit 300` 可快速试跑。

> ⚠ 首次运行前确认 `.env` 里 `HF_HUB_OFFLINE=false`（模板默认就是 false），否则没有缓存时
> 模型下载会被离线开关拦住；下载完成后可改回 `true` 完全离线。国内网络如访问 HuggingFace
> 慢，可取消注释 `HF_ENDPOINT=https://hf-mirror.com`。

### 6. 启动

```bash
# Web（推荐）：http://127.0.0.1:8000/
python -m xinglin.interfaces.web --mode hybrid --port 8000

# 命令行
python main.py                       # 交互式
python main.py -q "感冒有什么症状？"   # 单次提问

# Windows 也可直接双击
run_web.bat / run_cli.bat
```

## 四种运行模式

| 模式 | 说明 | 典型问题 |
|---|---|---|
| `hybrid`（默认） | 图谱 + 文献；按问题自动选路（可能落到 kg / rag / direct） | 2型糖尿病的治疗药物有哪些新进展？ |
| `rag` | 仅文献：稠密（Milvus）+ 稀疏（BM25）→ RRF 融合 | 糖尿病怎么治疗？ |
| `nl2cypher` | 仅图谱：模板查询 → NL2Cypher → 规则兜底 | 高血压有什么症状？ |
| `agent` | ReAct：模型自主决定调图谱还是查文献、调几次 | 糖尿病怎么治疗？常用药有哪些？ |

> 模式只在**启动时**指定（CLI `--mode`、Web 启动参数）；HTTP 请求体不带模式参数，
> 由系统自动选择——这是产品设计，不是限制。

## 接口

服务启动后：

- 对话界面：`GET /`
- 接口文档：`GET /docs`
- 依赖探活：`GET /health` → 逐项返回 neo4j / milvus / redis / llm 状态
- 问答接口：`POST /v1/chat`

```bash
curl -X POST http://127.0.0.1:8000/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"question":"感冒有什么症状？","session_id":"demo-1"}'
```

`session_id` 可选：传了就有短期记忆（同一会话的追问可省略主语），不传则每次独立问答。

响应字段：

```json
{
  "status": "ok",
  "mode": "kg",
  "reliability": "high",
  "answer": "...",
  "sources": [{"type": "kg", "label": "结构化知识", "relation": "has_symptom"}],
  "risk_notice": null,
  "meta": {}
}
```

## 配置

配置集中在 `.env`（由 `xinglin/config.py` 自动加载），常用项：

| 变量 | 默认 | 说明 |
|---|---|---|
| `NEO4J_URI` / `NEO4J_DATABASE` | `neo4j://127.0.0.1:7687` / `neo4j` | 图数据库 |
| `NEO4J_USER` / `NEO4J_PASSWORD` | `neo4j` / `12345678` | 本地开发默认值，部署请修改 |
| `MILVUS_URI` / `MILVUS_COLLECTION` | `http://localhost:19530` / `medical_lit` | 向量库 |
| `MILVUS_LOCAL_PATH` | 空 | 有值则改用嵌入式 Milvus Lite（本地文件） |
| `LLM_API_KEY` | 空 | 留空则读系统变量 `DEEPSEEK_API_KEY` |
| `RETRIEVAL_TOP_K` | `8` | 文献召回条数 |
| `SEARCH_SCORE_THRESHOLD` | `0.65` | 稠密路相似度阈值 |
| `GUARDRAIL_ENABLED` | `true` | 事实护栏开关（关掉省一次模型调用） |
| `HF_HUB_OFFLINE` | `false` | 首次下载嵌入模型前必须为 false；缓存后可改 true |
| `REDIS_URL` | `redis://localhost:6379/0` | 可选缓存，`--cache` 时启用 |

## 测试与评测

**单元测试**（全离线，CI 必跑）：

```bash
python -m pytest tests/ -q      # 223 passed
```

覆盖分层边界（AST 静态检查）、端口契约、业务规则、事实护栏、意图分类与路由、
Agent 编排与重试、Cypher 拼装校验、接口层 DTO。

**效果评测**（需真实服务，见 `evals/`）：

```bash
python -m evals.run_eval --dataset all --limit 2    # 分层评测
python -m evals.degradation                          # 6 种拉闸场景
python -m evals.ablation --only retrieval            # 检索消融 / 权重扫参
python -m evals.performance                          # 时延与并发
```

报告写入 `evals/reports/`。

## 项目结构

```text
xinglin_plus/
├── main.py                  统一入口
├── deploy/                  docker-compose（Neo4j + Milvus + Redis）
├── scripts/bootstrap.py     首次初始化：建图 + 建向量
├── frontend/index.html      单文件对话界面
├── xinglin/
│   ├── interfaces/          CLI / FastAPI
│   ├── application/         Agent + graph_flow（StateGraph）+ memory（短期记忆）+ runtime
│   ├── domain/              rag / graph / guardrail / rules / services
│   ├── infrastructure/      Neo4j / Milvus / LLM / Redis 适配器
│   └── fallback/            零 LLM 规则兜底链
├── tests/                   223 个离线用例
├── evals/                   评测集与脚本
├── data/                    medical.json + 20 篇 PDF
├── dict/                    8 类医学词典
└── docs/                    需求规格 / 技术文档 / DDD / 结构说明
```

文件级说明见 [docs/项目结构与文件说明.md](docs/项目结构与文件说明.md)。

## 常见问题

**Q：没有大模型 Key 能跑吗？**
能。系统会退化为模板回答（事实仍来自图谱/文献），`agent` 模式自动回落到 `hybrid`。

**Q：首次启动很慢？**
`scripts/bootstrap.py` 要建 8808 条疾病的图谱并向量化 20 篇 PDF；嵌入模型首次还需下载。

**Q：`/health` 显示 degraded？**
看 `dependencies` 哪项不是 `ok`：Redis 未启动不影响问答，只是没有缓存。

**Q：Windows 双击 bat 闪退？**
缺少 `.venv` 或端口被占用，窗口里会给出具体提示。

**Q：仓库为什么有 70MB 数据？**
`data/medical.json`（45MB）与 20 篇 PDF 用于离线重建图谱/向量库，保证 clone 后可复现。



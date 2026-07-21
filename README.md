# Industrial AI Assistant V1（工业智能助手）

面向工业设备故障知识的检索增强生成（RAG）演示系统。系统使用三路混合检索、Cross-Encoder 精选排序和 DashScope Qwen 生成答案，并通过 Gradio 提供问答、连续追问、检索证据和向量空间演示界面。

当前开发目录仍为 `Test_RAG_V8`；正式交付包及解压目录名称为 `Industrial_AI_Assistant_V1`。

## 当前数据规模

- 知识库文档：`data/知识库文档.docx`
- 父故障单元：1750 个
- 章节子块：7000 个
- 每个故障单元包含：标题、故障核心含义与影响、可能原因分析、系统性排查与解决步骤、总结
- Qdrant collection：`fault_children`

知识库覆盖 PR/SEG、MD、CH2/CH3、二冷水、二冷气、引锭、内外弧、压缩空气、仪表气等设备和系统。

## 检索与回答流程

### 三路检索

| 路径 | 方法 | 主要作用 |
|---|---|---|
| A | 标题优先命中与结构化过滤 | 精确名称、编号、设备和部位查询 |
| B | BM25 + jieba 领域词典 | 技术术语和关键词匹配 |
| C | bge-large-zh-v1.5 语义向量 | 症状描述和口语化问题 |

### 统一流程

```text
理解问题
→ 判断类型
→ 三路检索并融合
→ 保留 35 个初步查询结果
→ bge-reranker-v2-m3 精选排序
→ 保留 6 个精选参考结果
→ Qwen 流式生成答案
```

语义检索以章节子块为入口，召回后映射到父故障单元。Reranker 输入为“标题 + 命中章节 + 故障核心含义与影响 + 总结”，最终回答使用精选故障单元的完整信息。

## 连续追问

- 新问题和追问都重新经过检索与重排。
- 追问会结合最近的新主题和此前追问链进行内部改写。
- 六个演示主题配置了每题四轮、每轮四个追问按钮。
- 第四轮完成后恢复动态推荐追问。
- 手动输入的普通问题继续使用动态追问逻辑。

## 演示界面

- Gradio 双栏问答界面
- 流式回答
- 初步查询结果和精选参考结果
- 处理进度状态
- 六个用户问题快捷按钮
- 回答后的推荐追问
- “向量空间”二级页面
- 7 张可缩放、拖动和悬停查看元数据的 SVG

## 技术栈

| 组件 | 选型 |
|---|---|
| Embedding | `BAAI/bge-large-zh-v1.5`，本地 1024 维向量 |
| Reranker | `BAAI/bge-reranker-v2-m3`，本地 Cross-Encoder |
| 向量数据库 | Qdrant 本地持久化 |
| 关键词检索 | rank_bm25 + jieba |
| LLM | `qwen3-32b`，DashScope 兼容 OpenAI API |
| 界面 | Gradio 6 |
| 融合 | RRF（Reciprocal Rank Fusion） |

## 目录结构

```text
Test_RAG_V8/
├── app.py                         # Gradio 启动入口
├── build_index.py                 # 索引构建入口
├── requirements.txt               # 运行依赖（不重复安装 GPU Torch）
├── DEPLOY_AUTODL.md               # AutoDL 部署说明
├── .env.example                   # AutoDL 环境变量模板，不含密钥
├── data/                          # 知识库文档
├── models/                        # 本地模型，交付包不包含
├── index/                         # Qdrant、BM25、父块和 manifest
├── src/                           # RAG 业务实现
├── scripts/                       # 下载、自检、启动、打包等脚本
├── deliverables/embedding_demo/   # 向量空间演示资源
├── evaluation/                    # Quick、Chain、Golden 评测工具和结果
└── tests/                         # 模型与检索测试脚本
```

## Windows 本地运行

### 1. 安装环境

`requirements.txt` 不包含 Torch。新环境应先根据本机 CUDA 安装合适的 PyTorch，再安装项目依赖：

```powershell
python -m pip install -r requirements.txt
```

当前开发机也可以继续使用原来的 Miniconda 命令。

### 2. 下载模型

如果 `models/` 下没有模型：

```powershell
python -u scripts\download_models.py
```

模型通过 ModelScope 下载到：

```text
models/bge-large-zh-v1.5/
models/bge-reranker-v2-m3/
```

### 3. 配置 DashScope

```powershell
$env:DASHSCOPE_API_KEY = "实际的APIKey"
```

### 4. 使用现有索引或重建

项目已包含现有索引。只有知识库文档发生变化或索引自检失败时才需要运行：

```powershell
python -u build_index.py
```

重建前必须确认没有其他 `app.py` 进程占用 Qdrant。

### 5. 启动

```powershell
python -u app.py
```

默认地址：

```text
http://127.0.0.1:7860
```

## AutoDL 部署

正式交付包不包含模型，但包含代码、知识库、索引和向量空间资源。同事在 AutoDL 上通过 ModelScope 下载模型。

完整步骤见：[`DEPLOY_AUTODL.md`](DEPLOY_AUTODL.md)

生成交付包：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\package_autodl.ps1
```

输出：

```text
dist/Industrial_AI_Assistant_V1.tar.gz
```

解压后的根目录为：

```text
Industrial_AI_Assistant_V1/
```

AutoDL 使用 `0.0.0.0:6006`，本地浏览器通过 AutoDL“自定义服务”地址访问。当前演示方案不设置页面登录密码，演示结束后应及时关闭实例。

## 模型与索引说明

| 项目 | 用途 | 位置 |
|---|---|---|
| bge-large-zh-v1.5 | 语义向量编码 | `models/bge-large-zh-v1.5/` |
| bge-reranker-v2-m3 | 精选排序 | `models/bge-reranker-v2-m3/` |
| Qdrant | 7000 个章节向量 | `index/qdrant/` |
| BM25 | 关键词索引 | `index/bm25.pkl` |
| 父块 | 1750 个故障单元 | `index/parents.pkl` |
| Manifest | 文档快照、数量和健康检查 | `index/index_manifest.json` |

## 重要约束

- 不要把真实 `DASHSCOPE_API_KEY` 写入代码、README 或交付包。
- 不要在 `app.py` 正在运行时删除 Qdrant 锁文件或重建索引。
- Linux/AutoDL 不使用项目中的 Windows `libs`。
- 更换知识库文档后必须重新执行解析健康检查和索引构建。
- 正式演示前应完成一次前台启动、浏览器访问和完整问答检查，再切换为后台运行。

# Industrial AI Assistant V1 AutoDL 部署说明

本部署包包含代码、知识库文档、现有索引和向量空间演示资源，不包含本地模型、Windows `libs` 目录和 API Key。

## 1. 推荐实例

- AutoDL PyTorch Linux 镜像，Python 3.10～3.12。
- NVIDIA GPU 显存至少 12GB，推荐 16GB 以上。
- 内存至少 16GB，可用磁盘至少 20GB。
- 实例需要能够访问 ModelScope 和 DashScope。

本项目仅在本地加载 Embedding 和 Reranker。`qwen3-32b` 通过 DashScope API 调用，不会在 AutoDL 本地加载 32B 模型。

## 2. 上传和解压

将 `Industrial_AI_Assistant_V1.tar.gz` 上传到 `/root/autodl-tmp`，然后执行：

```bash
cd /root/autodl-tmp
tar -xzf Industrial_AI_Assistant_V1.tar.gz
cd Industrial_AI_Assistant_V1
```

## 3. 创建 Python 环境

复用 AutoDL PyTorch 镜像中已经支持 CUDA 的 Torch：

```bash
python -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

验证 GPU：

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO CUDA')"
```

输出中应包含 `True` 和显卡名称。

## 4. 下载模型

模型会通过 ModelScope 下载到项目相对目录 `models/`：

```bash
python -u scripts/download_models.py
```

完成后应存在：

```text
models/bge-large-zh-v1.5/
models/bge-reranker-v2-m3/
```

下载脚本检测到完整权重后会自动跳过，允许重复执行。

## 5. 配置环境变量

```bash
cp .env.example .env
nano .env
```

至少填写：

```text
DASHSCOPE_API_KEY=实际的DashScope API Key
GRADIO_SERVER_NAME=0.0.0.0
GRADIO_SERVER_PORT=6006
RAG_RERANKER_DEVICE=cuda
```

保存 `.env`。不要将真实 API Key 写入代码或再次打包。

当前演示方案不设置 Gradio 登录密码，因此任何获得 AutoDL 自定义服务地址的人都可以访问。演示结束后应关闭实例。

## 6. 部署自检

Windows 打包的 shell 文件在 Linux 上可能没有执行权限，先执行：

```bash
chmod +x scripts/check_autodl.sh scripts/start_autodl.sh
bash scripts/check_autodl.sh
```

自检会检查：

- PyTorch CUDA GPU；
- DashScope API Key 是否已设置，但不会发起付费请求；
- 两个模型是否存在；
- 知识库文档；
- 1750 个父故障单元；
- 7000 个章节子块；
- Qdrant collection 是否可读；
- 索引 manifest 是否与知识库一致。

如果现有 Qdrant 索引无法读取，再执行以下操作重建：

```bash
python -u build_index.py
```

正常情况下不需要重建索引。

## 7. 首次前台启动

```bash
bash scripts/start_autodl.sh
```

看到以下信息后，从 AutoDL 控制台打开 6006 端口对应的“自定义服务”：

```text
Reranker device: cuda
Running on local URL: http://0.0.0.0:6006
```

按 `Ctrl+C` 可以停止前台服务。

## 8. 后台运行

```bash
mkdir -p logs
nohup bash scripts/start_autodl.sh > logs/app.log 2>&1 &
echo $! > logs/app.pid
tail -f logs/app.log
```

停止后台服务：

```bash
kill "$(cat logs/app.pid)"
```

## 9. 演示前检查

1. 提前 30～60 分钟启动 AutoDL 实例。
2. 查看 `logs/app.log`，确认 Reranker 使用 `cuda`。
3. 在本地 Chrome 或 Edge 打开 AutoDL 自定义服务地址。
4. 先提交一个用户问题完成模型预热。
5. 检查六个用户问题、推荐追问、初步/精选查询结果。
6. 检查“向量空间”页面和七张 SVG。
7. 确认 DashScope API 余额和网络正常。
8. 演示结束后关闭 AutoDL 实例，避免继续计费和公开访问。

## 10. 常见问题

### 页面无法访问

确认 `.env` 中为：

```text
GRADIO_SERVER_NAME=0.0.0.0
GRADIO_SERVER_PORT=6006
```

并确认 AutoDL 控制台使用 6006 端口的自定义服务地址。

### Reranker 显示 CPU

执行：

```bash
source .venv/bin/activate
python -c "import torch; print(torch.cuda.is_available())"
```

如果输出 `False`，应更换带 CUDA PyTorch 的 AutoDL 镜像，不要通过普通 CPU 版 `pip install torch` 覆盖镜像环境。

### 提示模型不存在

重新执行：

```bash
python -u scripts/download_models.py
```

### Qdrant `.lock` 提示

先确认没有其他 `app.py` 进程：

```bash
ps -ef | grep '[p]ython.*app.py'
```

有进程时先停止该进程。不要在服务仍运行时删除锁文件或重建索引。

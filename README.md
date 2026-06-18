# MiniMind

> 本项目是基于 [jingyaogong/minimind](https://github.com/jingyaogong/minimind) 的衍生作品（fork），在其基础上做了个人改进与中文代码注释。
> 原项目采用 Apache License 2.0，本仓库沿用同一许可证并保留原作者版权声明。

从零开始训练一个小型语言模型，在单张 RTX 3090 上约 2 小时、花费约 3 元即可完成。

### 本仓库相对原项目的改动

- 为核心代码（`model/model_minimind.py`、`dataset/lm_dataset.py`、`trainer/train_pretrain.py`）补充了详细的中文逐行注释
- 整理了一套中文学习文档（`ARCHITECTURE.md` / `CODE_ANALYSIS.md` / `QUICK_REFERENCE.md` / `START_HERE.md` 等）
- 调整了 README 与部分脚本（`scripts/chat_api.py`）

---

## 项目简介

- 模型参数约 64M（Dense），或 198M/A64M（MoE）
- 架构对齐 Qwen3：RMSNorm、SwiGLU、RoPE、GQA
- 完整训练链路：Pretrain → SFT → LoRA → DPO → GRPO
- 支持 OpenAI 兼容 API，可接入 Open-WebUI 等前端

---

## 快速开始

### 安装

```bash
git clone <你的仓库地址>
cd minimind
pip install -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple
```

### 下载数据集

```bash
# 预训练数据（快速版，推荐）
modelscope download --dataset gongjy/minimind_dataset --local_dir ./dataset pretrain_t2t_mini.jsonl

# SFT 微调数据（推荐）
modelscope download --dataset gongjy/minimind_dataset --local_dir ./dataset sft_t2t_mini.jsonl

# DPO 数据（可选）
modelscope download --dataset gongjy/minimind_dataset --local_dir ./dataset dpo.jsonl

# GRPO/RLAIF 数据（可选）
modelscope download --dataset gongjy/minimind_dataset --local_dir ./dataset rlaif.jsonl
```

---

## 训练

> ⚠️ 所有训练脚本必须从 `trainer/` 目录运行（脚本使用相对路径 `../dataset`、`../out`）

```bash
cd trainer
```

### 1. 预训练

```bash
python train_pretrain.py \
    --hidden_size 768 \
    --num_hidden_layers 8 \
    --epochs 1 \
    --batch_size 16 \
    --dtype bfloat16
```

输出：`out/pretrain_768.pth`

### 2. SFT 全参微调

```bash
python train_full_sft.py \
    --from_weight pretrain \
    --hidden_size 768 \
    --num_hidden_layers 8 \
    --epochs 1 \
    --batch_size 16 \
    --dtype bfloat16
```

> `--from_weight` 只传前缀（如 `pretrain`），脚本自动拼接 `_768.pth`

输出：`out/full_sft_768.pth`

### 3. LoRA 微调

```bash
python train_lora.py \
    --from_weight full_sft \
    --epochs 2 \
    --batch_size 16 \
    --dtype bfloat16
```

### 4. DPO 偏好对齐

```bash
python train_dpo.py \
    --from_weight full_sft \
    --epochs 2 \
    --batch_size 8 \
    --dtype bfloat16
```

### 5. GRPO 强化学习

```bash
python train_grpo.py \
    --from_weight full_sft \
    --epochs 2 \
    --batch_size 8 \
    --dtype bfloat16
```

### 断点续训

```bash
python train_pretrain.py --from_resume 1
python train_full_sft.py --from_resume 1
```

---

## 推理

### 启动 API 服务（终端 1）

```bash
cd scripts
python serve_openai_api.py --load_from ../model --weight full_sft
```

服务监听 `http://localhost:8998`，兼容 OpenAI API 格式。

### 对话客户端（终端 2）

```bash
python scripts/chat_api.py
```

### WebUI

```bash
cd scripts
streamlit run web_demo.py
```

---

## 使用租用 GPU 训练（SSH 环境）

推荐使用 tmux 防止断连后训练中断：

```bash
tmux new -s train        # 新建会话
cd /root/minimind/trainer
python train_pretrain.py ...

# Ctrl+B, D              # 挂起（训练继续后台运行）
tmux attach -t train     # 重新连接
```

训练完成后，在**本地**下载模型：

```bash
scp -P <端口> root@<服务器IP>:/root/minimind/out/full_sft_768.pth ./
```

---

## 模型架构

| 配置 | 值 |
|------|-----|
| 参数量 | 64M（Dense） |
| hidden_size | 768 |
| num_hidden_layers | 8 |
| vocab_size | 6400 |
| q_heads / kv_heads | 8 / 4（GQA） |
| max_position_embeddings | 32768 |
| 激活函数 | SwiGLU |
| 位置编码 | RoPE（支持 YaRN 外推） |

---

## 训练成本参考（单卡 RTX 3090）

| 阶段 | 数据集 | 时间 | 成本 |
|------|--------|------|------|
| Pretrain | pretrain_t2t_mini | ≈1.2h | ≈1.6元 |
| SFT | sft_t2t_mini | ≈1.1h | ≈1.4元 |
| 合计 | | ≈2.3h | ≈3.0元 |

---

## 常见报错

| 错误 | 原因 | 解决 |
|------|------|------|
| `HFValidationError: Repo id must use alphanumeric` | 从项目根目录运行了训练脚本 | `cd trainer` 后再运行 |
| `FileNotFoundError: pretrain_768_768.pth` | `--from_weight` 传了 `pretrain_768` | 改为 `--from_weight pretrain` |
| `RepositoryNotFoundError` | `--load_from` 传了 `.pth` 文件路径 | 改为 `--load_from ../model` |
| 客户端 404 | 端口或模型名错误 | 确认 `base_url=http://localhost:8998/v1`，`model="minimind"` |
| 服务端 `FileNotFoundError ../out/...` | 从根目录运行了 `serve_openai_api.py` | `cd scripts` 后再运行 |

---

## 致谢

本项目基于 [jingyaogong/minimind](https://github.com/jingyaogong/minimind) 开发，原作者遵循 Apache 2.0 协议开源。

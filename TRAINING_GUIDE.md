# MiniMind 实战训练指南

基于实际训练经验整理，所有命令均已验证可用。

---

## 环境准备

```bash
git clone https://github.com/jingyaogong/minimind
cd minimind
pip install -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple
```

---

## 数据集下载（ModelScope）

所有数据放入 `dataset/` 目录：

```bash
# 预训练数据（快速版，约几百MB）
modelscope download --dataset gongjy/minimind_dataset --local_dir ./dataset pretrain_t2t_mini.jsonl

# SFT 微调数据
modelscope download --dataset gongjy/minimind_dataset --local_dir ./dataset sft_t2t_mini.jsonl

# DPO 数据（可选）
modelscope download --dataset gongjy/minimind_dataset --local_dir ./dataset dpo.jsonl

# RLAIF 数据（GRPO 用，可选）
modelscope download --dataset gongjy/minimind_dataset --local_dir ./dataset rlaif.jsonl
```

---

## 训练（必须在 trainer/ 目录下运行）

> ⚠️ 所有训练脚本使用相对路径 `../dataset`、`../out`，必须从 `trainer/` 目录执行。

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

输出：`../out/pretrain_768.pth`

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

> ⚠️ `--from_weight` 只传前缀（如 `pretrain`），脚本会自动拼接 `_768.pth`，不要写成 `pretrain_768`。

输出：`../out/full_sft_768.pth`

### 3. LoRA 微调（低显存）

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

### 5. GRPO 强化学习推理

```bash
python train_grpo.py \
    --from_weight full_sft \
    --epochs 2 \
    --batch_size 8 \
    --dtype bfloat16
```

---

## SSH 训练建议（恒源云 / 租用显卡）

使用 tmux 防止断连后训练中断：

```bash
tmux new -s train        # 新建会话
# 运行训练命令...
# Ctrl+B, D              # 挂起会话（训练继续）
tmux attach -t train     # 重新连接
```

---

## 从服务器下载模型

在**本地**终端运行：

```bash
scp -P <端口> root@<服务器IP>:/root/minimind/out/pretrain_768.pth ./
scp -P <端口> root@<服务器IP>:/root/minimind/out/full_sft_768.pth ./
```

---

## 本地推理

### 启动 API 服务端（终端1）

```bash
cd scripts
python serve_openai_api.py --load_from ../model --weight full_sft
```

服务启动后监听 `http://localhost:8998`

### 对话客户端（终端2）

```bash
python scripts/chat_api.py
```

### WebUI

```bash
cd scripts
streamlit run web_demo.py
```

---

## 常见报错

| 错误 | 原因 | 解决 |
|------|------|------|
| `HFValidationError: Repo id must use alphanumeric` | 从项目根目录运行了训练脚本 | `cd trainer` 后再运行 |
| `FileNotFoundError: pretrain_768_768.pth` | `--from_weight` 传了 `pretrain_768`，脚本自动拼接导致双重后缀 | 改为 `--from_weight pretrain` |
| `RepositoryNotFoundError` 在 serve 时 | `--load_from` 传了 `.pth` 文件路径 | 改为 `--load_from model` |
| 客户端 404 model not found | `chat_api.py` 端口或模型名错误 | 确认 `base_url=http://localhost:8998/v1`，`model="minimind"` |
| 服务端 `FileNotFoundError ../out/...` | 从根目录运行了 `serve_openai_api.py` | `cd scripts` 后再运行 |

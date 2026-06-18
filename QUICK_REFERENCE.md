# MiniMind 快速参考指南

## 🏗️ 架构概览

```
┌─────────────────────────────────────────────────────────────┐
│                     MiniMind 完整流程                        │
└─────────────────────────────────────────────────────────────┘

                        数据准备
                           ↓
        ┌──────────────────────────────────────┐
        │  Pretrain Data (预训练数据)          │
        │  SFT Data (监督微调数据)              │
        │  RL Data (强化学习数据)               │
        └──────────────────────────────────────┘
                           ↓
        ┌──────────────────────────────────────┐
        │  Tokenizer (分词器)                  │
        │  lm_dataset.py                       │
        └──────────────────────────────────────┘
                           ↓
        ┌──────────────────────────────────────┐
        │  Dataset Loaders                     │
        │  PretrainDataset / SFTDataset        │
        └──────────────────────────────────────┘
                           ↓
     ┌─────────────────────────────────────────────────┐
     │              训练管道 (Trainer)                  │
     ├─────────────────────────────────────────────────┤
     │ 1. Pretrain          → train_pretrain.py       │
     │ 2. SFT               → train_full_sft.py       │
     │ 3. LoRA              → train_lora.py           │
     │ 4. RLHF-DPO          → train_dpo.py            │
     │ 5. RLAIF-GRPO/PPO    → train_grpo.py           │
     │ 6. Agent RL          → train_agent.py          │
     │ 7. Distillation      → train_distillation.py   │
     └─────────────────────────────────────────────────┘
                           ↓
        ┌──────────────────────────────────────┐
        │  Model Checkpoints                   │
        │  (预训练/微调权重)                    │
        └──────────────────────────────────────┘
                           ↓
     ┌─────────────────────────────────────────────────┐
     │             推理 & 服务                         │
     ├─────────────────────────────────────────────────┤
     │ • serve_openai_api.py  (OpenAI API兼容)         │
     │ • web_demo.py          (Streamlit WebUI)        │
     │ • chat_api.py          (Chat接口)               │
     │ • eval_llm.py          (基准测评)               │
     └─────────────────────────────────────────────────┘
```

---

## 📦 核心模块对应关系

### 模型层 (model/)

```python
# 完整模型组成：

MiniMindForCausalLM (完整模型)
    ├── embedding (词嵌入)
    ├── layers[i] (8层变换器块)
    │   ├── TransformerBlock
    │   │   ├── input_layernorm (RMSNorm)
    │   │   ├── attention (多头自注意力)
    │   │   │   ├── q_proj, k_proj, v_proj (投影)
    │   │   │   ├── q_norm, k_norm (查询/键标准化)
    │   │   │   ├── o_proj (输出投影)
    │   │   │   └── FlashAttention/标准注意力
    │   │   ├── post_attention_layernorm (RMSNorm)
    │   │   └── mlp (前馈或MoE)
    │   │       ├── FeedForward (标准FFN)
    │   │       │   ├── gate_proj (门控投影)
    │   │       │   ├── up_proj (上投影)
    │   │       │   ├── down_proj (下投影)
    │   │       │   └── silu (SiLU激活)
    │   │       └── MOEFeedForward (可选MoE)
    │   │           ├── router (路由网络)
    │   │           ├── experts[j] (多个专家FFN)
    │   │           └── aux_loss (负载均衡损失)
    │   └── RoPE (旋转位置编码)
    ├── norm (最终层标准化)
    └── lm_head (输出投影到词汇表)
```

### 数据层 (dataset/)

```
lm_dataset.py
    ├── PretrainDataset (预训练)
    │   └── "text" → tokens → [BOS] + tokens + [EOS] + PAD
    │       标签：mask掉padding，其余为next-token预测任务
    │
    └── SFTDataset (监督微调)
        └── conversations (多轮对话)
            ├── system 消息
            ├── user 消息
            └── assistant 消息 (仅此部分计算loss)
                ├── 支持tool_calls
                ├── 支持reasoning_content
                └── 支持<think>标签
```

### 训练层 (trainer/)

```
训练完整流程：

1. train_pretrain.py
   数据: PretrainDataset
   目标: 最小化语言建模loss
   输出: pretrain_768.pth

2. train_full_sft.py
   输入: 预训练权重
   数据: SFTDataset
   目标: 对齐模型行为到目标风格
   输出: full_sft_768.pth

3. train_lora.py
   输入: 预训练或SFT权重
   方法: 低秩适配 (rank=8,16)
   优点: 参数少，速度快
   输出: lora/lora_768.pth

4. train_dpo.py
   输入: 对比数据 (chosen/rejected)
   目标: Direct Preference Optimization
   输出: dpo_768.pth

5. train_ppo.py / train_grpo.py
   输入: 奖励模型 + 推理引擎
   方法: 近端策略优化
   输出: ppo_768.pth

6. train_agent.py
   输入: 工具定义 + 环境反馈
   方法: Agentic强化学习
   输出: agent_768.pth

7. train_distillation.py
   输入: 大模型 + 小模型
   方法: 知识蒸馏
   输出: distilled_768.pth
```

### 服务层 (scripts/)

```
serve_openai_api.py
    ├── /v1/chat/completions (OpenAI兼容)
    ├── 流式输出 (streaming)
    ├── 工具调用 (tool_calls)
    └── 思考过程 (open_thinking)

web_demo.py
    └── Streamlit WebUI
        ├── 对话界面
        ├── 历史记录
        └── 参数调整

eval_llm.py
    └── 基准测评
        ├── C-Eval
        ├── C-MMLU
        └── OpenBookQA
```

---

## 🔑 关键概念速查

### 注意力机制 (Attention)

| 概念 | 说明 | 作用 |
|------|------|------|
| **RoPE** | 旋转位置编码 | 相对位置感知，支持外推 |
| **GQA** | 分组查询注意力 | KV头数 < Q头数，减少计算 |
| **FlashAttention** | I/O感知注意力 | O(N)内存，加速推理 |
| **KV缓存** | 键值缓存 | 推理时重用历史K,V |
| **CausalMask** | 因果掩码 | 禁止看到未来token |

### 前馈网络 (FFN)

| 类型 | 公式 | 优点 |
|------|------|------|
| **标准FFN** | up → ReLU → down | 简单，计算快 |
| **门控FFN** | (gate*up) → down | 更灵活，学习能力强 |
| **MoE** | router → experts → weighted_sum | 参数多，激活少 |

### 训练技巧 (Training)

| 技巧 | 原理 | 何时用 |
|------|------|--------|
| **梯度累积** | 多batch梯度相加 | 显存不足时 |
| **混合精度** | float16/bfloat16 + float32 | 总是用（速度+节省显存） |
| **梯度检查点** | 不保存中间激活 | 序列长，显存紧张 |
| **学习率调度** | 余弦退火 | 稳定收敛 |
| **梯度裁剪** | clip_grad_norm | 防止梯度爆炸 |

---

## ⚡ 常见命令

### 预训练

```bash
# 基础预训练
python trainer/train_pretrain.py \
    --epochs 2 \
    --batch_size 32 \
    --hidden_size 768 \
    --num_hidden_layers 8 \
    --learning_rate 5e-4 \
    --max_seq_len 340

# 使用MoE架构
python trainer/train_pretrain.py \
    --use_moe 1 \
    --num_experts 4 \
    --num_experts_per_tok 1

# 多卡训练（DDP）
torchrun --nproc_per_node 2 trainer/train_pretrain.py \
    --batch_size 16

# 启用wandb日志
python trainer/train_pretrain.py \
    --use_wandb \
    --wandb_project "MiniMind-Pretrain"

# 续训（自动恢复）
python trainer/train_pretrain.py \
    --from_resume 1
```

### 监督微调

```bash
# 从预训练权重继续
python trainer/train_full_sft.py \
    --from_weight pretrain_768 \
    --epochs 3 \
    --batch_size 16 \
    --learning_rate 1e-4

# 使用wandb追踪
python trainer/train_full_sft.py \
    --from_weight pretrain_768 \
    --use_wandb \
    --wandb_project "MiniMind-SFT"
```

### LoRA微调

```bash
# LoRA低秩适配
python trainer/train_lora.py \
    --from_weight full_sft_768 \
    --lora_rank 8 \
    --learning_rate 5e-4

# 应用LoRA（推理）
python scripts/serve_openai_api.py \
    --weight pretrain_768 \
    --lora_weight lora_768
```

### 强化学习

```bash
# DPO (Direct Preference Optimization)
python trainer/train_dpo.py \
    --from_weight full_sft_768

# PPO (Proximal Policy Optimization)
python trainer/train_ppo.py \
    --from_weight full_sft_768 \
    --reward_model_path ./reward_model.pth

# GRPO (Group Relative Policy Optimization)
python trainer/train_grpo.py \
    --from_weight full_sft_768
```

### 推理与服务

```bash
# 启动OpenAI兼容API
python scripts/serve_openai_api.py \
    --load_from model \
    --weight pretrain_768 \
    --port 8000

# 启动Streamlit WebUI
streamlit run scripts/web_demo.py

# 基准测评
python eval_llm.py \
    --model_path ./out/full_sft_768.pth \
    --benchmark c-eval

# 工具调用评测
python scripts/eval_toolcall.py \
    --model_path ./out/full_sft_768.pth
```

---

## 📊 性能对比

### 模型规模

```
MiniMind系列规模对比：

配置              | 参数量  | Flash | 显存(GB) | 推理速度
----------------|--------|-------|---------|----------
Dense-64M       | 64M    | ✓     | 0.5-1   | 最快
Dense-128M      | 128M   | ✓     | 1-2     | 快
Dense-256M      | 256M   | ✓     | 2-4     | 中等
MoE-4x128M      | 256M*  | ✓     | 1-2     | 较快**
MoE-8x128M      | 512M*  | ✓     | 2-4     | 快**

* 激活参数小于总参数
** 每token激活少数专家，推理快
```

### 精度对比

```
           | 大小   | 精度   | 显存  | 速度
-----------|--------|--------|-------|-----
float32    | 4B/数字| 高     | 多   | 慢
float16    | 2B/数字| 中     | 少   | 快（但易下溢）
bfloat16   | 2B/数字| 中     | 少   | 快（稳定）
int8量化   | 1B/数字| 低     | 最少  | 最快
```

推荐：**bfloat16**（速度与稳定性平衡）

---

## 🐛 常见问题速查

### Q: 如何处理显存不足？

```python
# 方案1：减少batch_size
--batch_size 8

# 方案2：梯度累积
--accumulation_steps 16  # 等效 batch_size=32

# 方案3：梯度检查点（显存换时间）
--use_gradient_checkpointing 1

# 方案4：使用bfloat16
--dtype bfloat16

# 方案5：使用MoE（参数多但激活少）
--use_moe 1
```

### Q: 如何加速训练？

```python
# 1. 启用torch.compile（PyTorch 2.0+）
--use_compile 1

# 2. 使用FlashAttention（自动启用）
# 需要：triton >= 2.0, torch >= 2.0

# 3. 使用bfloat16混合精度
--dtype bfloat16

# 4. 使用多卡DDP
torchrun --nproc_per_node 2 ...

# 5. 减少验证频率
--eval_interval 100
```

### Q: 如何获得更好的效果？

```python
# 1. 增加训练数据
--data_path /path/to/more/data

# 2. 增加训练轮数
--epochs 10

# 3. 调整学习率
--learning_rate 1e-4

# 4. 使用SFT而不仅仅预训练
# 先 train_pretrain → train_full_sft

# 5. 使用强化学习微调
# train_dpo / train_ppo

# 6. 模型蒸馏（知识转移）
--train_distillation 1
```

### Q: 如何在CPU上运行？

```python
python trainer/train_pretrain.py \
    --device cpu \
    --batch_size 1 \
    --dtype float32  # CPU不支持bfloat16

# 注：CPU速度会很慢，仅用于测试
```

---

## 🎯 推荐工作流

### 最小成本方案（3块钱）

```
1. 预训练 (2小时)
   python trainer/train_pretrain.py \
       --epochs 1 \
       --batch_size 16 \
       --hidden_size 512 \
       --num_hidden_layers 6 \
       --max_seq_len 512

2. SFT微调 (0.5小时)
   python trainer/train_full_sft.py \
       --from_weight pretrain_512 \
       --epochs 1 \
       --batch_size 8

3. 推理验证
   python scripts/serve_openai_api.py \
       --weight full_sft_512
```

### 高质量方案

```
1. 预训练 (8-16小时)
   --epochs 3-5 \
   --batch_size 64 \
   --hidden_size 768 \
   --num_hidden_layers 12 \
   --data_path large_dataset.jsonl

2. SFT 微调 (2-4小时)
   --epochs 3 \
   --batch_size 32 \
   --learning_rate 5e-5

3. DPO 对齐 (1-2小时)
   python trainer/train_dpo.py \
       --from_weight full_sft_768

4. 推理优化
   python trainer/train_distillation.py  # (可选)
```

---

## 📚 学习路线

```
初级 (1-2天)
  ├─ 理解Transformer架构
  ├─ 阅读 model_minimind.py (RMSNorm, RoPE, Attention)
  └─ 运行 train_pretrain.py 预训练

中级 (3-5天)
  ├─ 理解注意力机制细节
  ├─ 学习 SFT 监督微调
  ├─ 尝试 LoRA 参数高效微调
  └─ 理解 KV缓存 推理优化

高级 (1-2周)
  ├─ 学习强化学习 (DPO, PPO)
  ├─ 理解 MoE 架构
  ├─ 实现 Tool Use 工具调用
  └─ 自定义数据集和模型扩展
```

---

## 🔗 重要文件速查

| 文件 | 行数 | 关键内容 |
|------|------|----------|
| `model/model_minimind.py` | ~400 | RMSNorm, RoPE, Attention, FFN, MoE |
| `dataset/lm_dataset.py` | ~200 | PretrainDataset, SFTDataset |
| `trainer/train_pretrain.py` | ~150 | 训练循环，学习率调度 |
| `trainer/trainer_utils.py` | ~200 | 分布式训练，检查点管理 |
| `scripts/serve_openai_api.py` | ~300 | API服务，流式输出 |

希望这份快速参考对你有帮助！🚀

# MiniMind 项目代码详细解析

## 📋 目录
1. [项目概述](#项目概述)
2. [项目结构](#项目结构)
3. [核心模块详解](#核心模块详解)
4. [模型架构](#模型架构)
5. [数据处理](#数据处理)
6. [训练流程](#训练流程)
7. [推理与服务](#推理与服务)
8. [关键算法](#关键算法)
9. [使用指南](#使用指南)

---

## 项目概述

**MiniMind** 是一个从零开始训练超小型语言模型的开源教学项目。核心目标是用3块钱的服务器成本和2小时的训练时间，训练出一个约64M参数的语言模型。

### 主要特点
- **极简架构**：所有核心代码从零用PyTorch实现，无第三方高层抽象
- **完整训练链路**：覆盖预训练、微调、LoRA、RLHF、DPO、PPO等全阶段
- **轻量级**：最小版本体积约为GPT-3的1/2700
- **易于理解**：代码结构清晰，适合学习和复现

---

## 项目结构

```
minimind/
├── model/                      # 核心模型代码
│   ├── model_minimind.py      # MiniMind主模型 (Dense + MoE)
│   ├── model_lora.py          # LoRA微调模块
│   ├── tokenizer.json         # 分词器文件
│   └── __init__.py
│
├── trainer/                    # 训练脚本集合
│   ├── train_pretrain.py      # 预训练 (Pretrain)
│   ├── train_full_sft.py      # 监督微调 (SFT)
│   ├── train_lora.py          # LoRA微调
│   ├── train_dpo.py           # DPO强化学习
│   ├── train_grpo.py          # GRPO强化学习
│   ├── train_ppo.py           # PPO强化学习
│   ├── train_distillation.py  # 模型蒸馏
│   ├── train_agent.py         # Agentic RL
│   ├── train_tokenizer.py     # 分词器训练
│   ├── rollout_engine.py      # 推理引擎
│   ├── trainer_utils.py       # 训练工具函数
│   └── __init__.py
│
├── dataset/                    # 数据集处理
│   ├── lm_dataset.py          # 数据加载与预处理
│   ├── dataset.md             # 数据说明
│   └── __init__.py
│
├── scripts/                    # 推理和服务脚本
│   ├── serve_openai_api.py    # OpenAI API兼容服务
│   ├── chat_api.py            # Chat API
│   ├── web_demo.py            # Streamlit WebUI
│   ├── eval_toolcall.py       # 工具调用评测
│   └── convert_model.py       # 模型转换
│
├── eval_llm.py               # 基准测评脚本
├── requirements.txt          # 依赖配置
├── README.md                 # 中文说明
├── README_en.md              # 英文说明
└── LICENSE                   # Apache 2.0协议
```

---

## 核心模块详解

### 1. model_minimind.py - 模型核心

#### 1.1 MiniMindConfig - 配置类

```python
class MiniMindConfig(PretrainedConfig):
    """MiniMind 模型配置类，兼容 transformers 框架"""
    
    # 基础配置
    hidden_size: int = 768              # 隐藏层维度
    num_hidden_layers: int = 8          # 变换器层数
    num_attention_heads: int = 8        # 注意力头数
    num_key_value_heads: int = 4        # KV头数（GQA优化）
    
    # 词汇与位置编码
    vocab_size: int = 6400              # 词汇表大小
    max_position_embeddings: int = 32768 # 最大序列长度
    rope_theta: float = 1e6             # RoPE基数
    
    # 激活函数与中间层
    hidden_act: str = 'silu'            # 激活函数类型
    intermediate_size: int = ?          # FFN中间层维度（计算：ceil(hidden_size * π / 64) * 64）
    
    # MoE配置（可选）
    use_moe: bool = False               # 是否使用MoE架构
    num_experts: int = 4                # 专家数量
    num_experts_per_tok: int = 1        # 每token激活的专家数
    moe_intermediate_size: int = ?      # MoE中间层维度
    router_aux_loss_coef: float = 5e-4  # 路由损失系数
    
    # 高级特性
    flash_attn: bool = True             # 使用FlashAttention
    inference_rope_scaling: bool = False # 推理时RoPE外推（YaRN）
    rms_norm_eps: float = 1e-6          # RMSNorm epsilon
```

**关键设计**：
- **GQA (Grouped Query Attention)**：`num_key_value_heads < num_attention_heads` 减少计算量
- **RoPE (Rotary Position Embedding)**：相对位置编码，比绝对位置编码更优
- **YaRN 外推**：支持超过训练长度的文本处理

#### 1.2 RMSNorm - 层标准化

```python
class RMSNorm(torch.nn.Module):
    """
    Root Mean Square Layer Normalization
    相比LayerNorm计算更快，参数更少
    
    公式：y = (x / √(mean(x²) + ε)) * w
    """
    def norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
    
    def forward(self, x):
        return (self.weight * self.norm(x.float())).type_as(x)
```

**优势**：
- 计算成本低（只需计算平方和的平均值）
- 参数少（只有缩放系数，无平移）
- 更稳定的梯度流

#### 1.3 RoPE - 旋转位置编码

```python
def precompute_freqs_cis(dim: int, end: int, rope_base: float, rope_scaling: dict):
    """
    预计算RoPE频率矩阵
    
    RoPE原理：
    - 将位置信息编码为复数旋转
    - Q和K分别旋转不同角度
    - 点积自动包含相对位置信息
    
    YaRN扩展：支持长文本外推
    f'(i) = f(i) * ((1-γ) + γ/s)  其中γ∈[0,1]
    """
    freqs = 1.0 / (rope_base ** (torch.arange(0, dim, 2).float() / dim))
    
    # YaRN缩放逻辑
    if rope_scaling is not None:
        # 对高频和低频分别处理，保留低频，压缩高频
        inv_dim = lambda b: (dim * math.log(orig_max / (b * 2 * math.pi))) / (2 * math.log(rope_base))
        low, high = max(floor(inv_dim(beta_fast)), 0), min(ceil(inv_dim(beta_slow)), dim // 2)
        ramp = torch.clamp((torch.arange(dim // 2) - low) / max(high - low, 0.001), 0, 1)
        freqs = freqs * (1 - ramp + ramp / factor)
    
    # 生成cos和sin表
    t = torch.arange(end)
    freqs = torch.outer(t, freqs)
    freqs_cos = torch.cat([cos(freqs), cos(freqs)], dim=-1)
    freqs_sin = torch.cat([sin(freqs), sin(freqs)], dim=-1)
    return freqs_cos, freqs_sin

def apply_rotary_pos_emb(q, k, cos, sin):
    """
    应用旋转位置编码
    
    x_rotated = x * cos + rotate_half(x) * sin
    其中rotate_half(x) = [-x_后半部分, x_前半部分]
    """
    def rotate_half(x):
        return torch.cat((-x[..., x.shape[-1] // 2:], x[..., : x.shape[-1] // 2]), dim=-1)
    
    q_embed = q * cos + rotate_half(q) * sin
    k_embed = k * cos + rotate_half(k) * sin
    return q_embed, k_embed
```

**优势**：
- 相对位置编码：自动捕捉token间相对距离
- 外推能力强：可处理超过训练长度的序列
- 硬件友好：完全兼容FlashAttention

#### 1.4 Attention - 多头自注意力

```python
class Attention(nn.Module):
    """
    分组查询注意力（GQA）
    
    结构：
    - Q: (batch, seq, num_heads * head_dim)
    - K,V: (batch, seq, num_kv_heads * head_dim)  [K,V头数 < Q头数]
    
    推理流程：
    1. 线性投影：Q = x @ W_q, K = x @ W_k, V = x @ W_v
    2. 应用RMSNorm到Q,K（防止梯度爆炸）
    3. 应用RoPE位置编码
    4. KV缓存（推理优化）：重用历史K,V避免重复计算
    5. 多头处理：repeat_kv扩展K,V维度
    6. FlashAttention或标准注意力计算
    7. 输出投影：output @ W_o
    """
    
    def forward(self, x, position_embeddings, past_key_value=None, use_cache=False):
        # 线性投影
        xq = self.q_proj(x)      # (batch, seq, hidden)
        xk = self.k_proj(x)      # (batch, seq, kv_dim)
        xv = self.v_proj(x)      # (batch, seq, kv_dim)
        
        # 重塑为多头格式
        xq = xq.view(batch, seq, num_heads, head_dim)
        xk = xk.view(batch, seq, num_kv_heads, head_dim)
        xv = xv.view(batch, seq, num_kv_heads, head_dim)
        
        # RMSNorm（查询和键标准化）
        xq, xk = self.q_norm(xq), self.k_norm(xk)
        
        # RoPE位置编码
        cos, sin = position_embeddings
        xq, xk = apply_rotary_pos_emb(xq, xk, cos, sin)
        
        # KV缓存（推理优化）
        if past_key_value is not None:
            xk = torch.cat([past_key_value[0], xk], dim=1)
            xv = torch.cat([past_key_value[1], xv], dim=1)
        
        # 转置为注意力计算格式：(batch, num_heads, seq, head_dim)
        xq = xq.transpose(1, 2)
        xk = repeat_kv(xk, n_rep).transpose(1, 2)
        xv = repeat_kv(xv, n_rep).transpose(1, 2)
        
        # 注意力计算（使用FlashAttention或标准实现）
        if self.flash and seq_len > 1:
            output = F.scaled_dot_product_attention(xq, xk, xv, is_causal=True)
        else:
            scores = (xq @ xk.transpose(-2, -1)) / sqrt(head_dim)
            scores[:, :, :, -seq_len:] += torch.full((seq_len, seq_len), -inf).triu(1)
            attn = F.softmax(scores, dim=-1)
            output = attn @ xv
        
        # 输出投影
        output = output.transpose(1, 2).reshape(batch, seq, hidden)
        output = self.o_proj(output)
        return output, (xk, xv) if use_cache else None
```

**关键优化**：
- **GQA**：减少K,V计算量，保持Q维度
- **RoPE + RMSNorm**：更好的位置感知和梯度稳定性
- **FlashAttention**：O(N)内存复杂度的高效注意力
- **KV缓存**：推理时避免重复计算

#### 1.5 FeedForward - 前馈网络

```python
class FeedForward(nn.Module):
    """
    前馈网络（FFN）
    
    结构：
    x → gate_proj → silu → mul → down_proj → output
         ↓
         up_proj ↗
    
    即：FFN(x) = down_proj(silu(gate_proj(x)) * up_proj(x))
    相比标准FFN(x) = down_proj(ReLU(up_proj(x)))更优：
    - SiLU激活函数平滑度更好
    - 门控机制(gate_proj * up_proj)可学习门控能力
    """
    def forward(self, x):
        return self.down_proj(
            self.act_fn(self.gate_proj(x)) * self.up_proj(x)
        )
```

#### 1.6 MOEFeedForward - MoE前馈网络

```python
class MOEFeedForward(nn.Module):
    """
    MoE (Mixture of Experts) 前馈网络
    
    原理：
    1. 路由器(Router)学习为每个token分配专家
    2. 每token只激活top-k个专家（通常k=1或2）
    3. 专家输出加权求和
    
    优势：
    - 总参数增加，但激活参数不变
    - 提高模型容量，参数利用率高
    - 支持动态选择最合适的专家
    
    损失函数：
    总损失 = 主任务损失 + aux_loss
    其中aux_loss鼓励负载均衡（每个专家被使用次数均匀）
    """
    def __init__(self, config: MiniMindConfig):
        self.router = nn.Linear(config.hidden_size, config.num_experts)
        self.experts = nn.ModuleList([
            FeedForward(config, config.moe_intermediate_size)
            for _ in range(config.num_experts)
        ])
    
    def forward(self, x):
        # 路由：计算每个token对每个专家的概率
        router_logits = self.router(x)  # (batch, seq, num_experts)
        
        # 选择top-k专家
        weights, selected_experts = torch.topk(
            F.softmax(router_logits, dim=-1),
            k=self.config.num_experts_per_tok
        )  # (batch, seq, k)
        
        # 调用专家并加权
        output = torch.zeros_like(x)
        for i, expert in enumerate(self.experts):
            mask = (selected_experts == i).any(dim=-1)
            output[mask] += expert(x[mask]) * weights[mask].sum(dim=-1, keepdim=True)
        
        # 计算辅助损失（负载均衡）
        aux_loss = compute_aux_loss(router_logits, selected_experts)
        return output, aux_loss
```

#### 1.7 TransformerBlock - 变换器块

```python
class TransformerBlock(nn.Module):
    """
    单个变换器块
    
    结构（Pre-Norm）：
    x → RMSNorm → Attention → Residual Connection → x'
    x' → RMSNorm → FFN → Residual Connection → output
    
    Pre-Norm优势：
    - 梯度流更稳定
    - 不需要特殊初始化
    """
    def forward(self, x, position_embeddings, past_key_value=None, use_cache=False):
        # 自注意力
        attn_out, kv_cache = self.attention(
            self.input_layernorm(x),
            position_embeddings,
            past_key_value,
            use_cache
        )
        x = x + attn_out  # Residual connection
        
        # 前馈网络
        if self.use_moe:
            ffn_out, aux_loss = self.mlp(self.post_attention_layernorm(x))
        else:
            ffn_out = self.mlp(self.post_attention_layernorm(x))
            aux_loss = None
        
        output = x + ffn_out
        return output, kv_cache, aux_loss
```

#### 1.8 MiniMindForCausalLM - 完整模型

```python
class MiniMindForCausalLM(PreTrainedModel, GenerationMixin):
    """
    MiniMind 因果语言模型
    
    完整结构：
    input_ids → embedding → (pos_emb) → [TransformerBlock] × num_layers → final_norm → lm_head → logits
    """
    def __init__(self, config: MiniMindConfig):
        self.embedding = nn.Embedding(config.vocab_size, config.hidden_size)
        
        self.layers = nn.ModuleList([
            TransformerBlock(config) for _ in range(config.num_hidden_layers)
        ])
        
        self.norm = RMSNorm(config.hidden_size)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
    
    def forward(self, input_ids, labels=None, past_key_values=None, use_cache=False):
        # 嵌入层
        x = self.embedding(input_ids)
        
        # 预计算位置编码
        position_embeddings = precompute_freqs_cis(...)
        
        # 通过各层
        new_kv_caches = []
        for layer in self.layers:
            x, kv_cache, aux_loss = layer(x, position_embeddings, ...)
            new_kv_caches.append(kv_cache)
        
        # 最后层标准化
        x = self.norm(x)
        
        # logits投影
        logits = self.lm_head(x)
        
        # 计算损失
        loss = None
        if labels is not None:
            loss = cross_entropy(logits.view(-1, vocab_size), labels.view(-1))
            aux_loss = sum(aux_loss for l in layers)  # MoE辅助损失
            loss = loss + aux_loss
        
        return CausalLMOutput(
            loss=loss,
            logits=logits,
            past_key_values=new_kv_caches if use_cache else None
        )
```

---

### 2. lm_dataset.py - 数据处理

#### 2.1 预处理函数

```python
def pre_processing_chat(conversations, add_system_ratio=0.2):
    """
    对话预处理
    
    功能：
    1. 保留Tool Use数据（带tools/tool_calls标记）
    2. 概率性添加System消息（20%概率）
    3. 从预定义列表随机选择System提示
    
    System提示包括：
    - 知识丰富的AI助手
    - minimind自我介绍
    - 专业/友好的风格描述
    """
    if any(conv.get('tools') for conv in conversations):
        return conversations
    
    if conversations[0].get('role') != 'system':
        if random.random() < add_system_ratio:
            return [{'role': 'system', 'content': random.choice(SYSTEM_PROMPTS)}] + conversations
    return conversations

def post_processing_chat(prompt_content, empty_think_ratio=0.2):
    """
    后处理（思考标签）
    
    功能：以80%概率移除空的<think></think>标签
    用途：清理数据中的空思考标记
    """
    if '<think>\n\n</think>\n\n' in prompt_content:
        if random.random() > empty_think_ratio:
            prompt_content = prompt_content.replace('<think>\n\n</think>\n\n', '')
    return prompt_content
```

#### 2.2 PretrainDataset - 预训练数据集

```python
class PretrainDataset(Dataset):
    """
    预训练数据集
    
    输入格式：
    ```json
    {
        "text": "中文文本或英文文本..."
    }
    ```
    
    处理流程：
    1. 分词：使用tokenizer转为token ID
    2. 添加特殊标记：[BOS] + tokens + [EOS]
    3. 填充：右填充至max_length
    4. 标签生成：复制input_ids，padding位置标记为-100（损失函数忽略）
    
    输出格式：
    - input_ids: [max_length]
    - labels: [max_length]  （用于计算loss）
    """
    def __init__(self, data_path, tokenizer, max_length=512):
        self.samples = load_dataset('json', data_files=data_path, split='train')
    
    def __getitem__(self, index):
        sample = self.samples[index]
        # 分词（保留原始BOS/EOS）
        tokens = self.tokenizer(
            str(sample['text']),
            add_special_tokens=False,
            max_length=self.max_length - 2,
            truncation=True
        ).input_ids
        
        # 添加BOS和EOS
        tokens = [self.tokenizer.bos_token_id] + tokens + [self.tokenizer.eos_token_id]
        
        # 填充
        input_ids = tokens + [self.tokenizer.pad_token_id] * (self.max_length - len(tokens))
        
        # 创建标签（mask掉padding）
        labels = input_ids.clone()
        labels[input_ids == self.tokenizer.pad_token_id] = -100
        
        return input_ids, labels
```

#### 2.3 SFTDataset - 监督微调数据集

```python
class SFTDataset(Dataset):
    """
    监督微调（SFT）数据集
    
    输入格式（JSONL）：
    ```json
    {
        "conversations": [
            {
                "role": "system",
                "content": "你是一个AI助手",
                "tools": "[{...}]"  // 可选：工具描述
            },
            {
                "role": "user",
                "content": "用户提问内容"
            },
            {
                "role": "assistant",
                "content": "AI回答",
                "tool_calls": "[{...}]",  // 可选：工具调用
                "reasoning_content": "思考过程"  // 可选：内部推理
            }
        ]
    }
    ```
    
    支持功能：
    - Tool Use：工具调用
    - Reasoning：显式思考标记
    - 多轮对话
    
    处理流程：
    1. 加载数据和特征定义
    2. 对话模板应用（chat_template）
    3. 生成损失标签（仅对assistant部分计算loss）
    """
    
    def create_chat_prompt(self, conversations):
        """
        使用tokenizer的chat_template转换为prompt文本
        
        示例输出：
        <s>user
        用户问题
        </s>
        
        <s>assistant
        模型回答
        </s>
        """
        messages = []
        tools = None
        
        for message in conversations:
            # 解析工具定义
            if message.get("role") == "system" and message.get("tools"):
                tools = json.loads(message["tools"])
            # 解析工具调用
            if message.get("tool_calls") and isinstance(message["tool_calls"], str):
                message["tool_calls"] = json.loads(message["tool_calls"])
            messages.append(message)
        
        # 应用模板
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            tools=tools
        )
    
    def generate_labels(self, input_ids):
        """
        生成训练标签
        
        标签逻辑：
        - 所有非assistant部分：label = -100（不计入loss）
        - Assistant部分：label = input_ids（计算next token预测loss）
        
        这样只训练模型预测assistant的回答，不训练重复输入
        """
        labels = [-100] * len(input_ids)
        i = 0
        
        while i < len(input_ids):
            # 查找 <s>assistant 标记
            if input_ids[i:i + len(self.bos_id)] == self.bos_id:
                start = i + len(self.bos_id)
                end = start
                
                # 查找结尾 </s> 标记
                while end < len(input_ids):
                    if input_ids[end:end + len(self.eos_id)] == self.eos_id:
                        break
                    end += 1
                
                # 标记assistant部分为可训练
                for j in range(start, min(end + len(self.eos_id), self.max_length)):
                    labels[j] = input_ids[j]
                
                i = end + len(self.eos_id)
            else:
                i += 1
        
        return labels
```

---

### 3. 训练脚本解析

#### 3.1 train_pretrain.py - 预训练

```python
def train_epoch(epoch, loader, iters, start_step=0, wandb=None):
    """
    训练一个epoch的流程
    
    关键步骤：
    1. 学习率调度：余弦退火
    2. 混合精度训练：自动转换为float16/bfloat16
    3. 梯度累积：多个batch的梯度相加
    4. 梯度裁剪：防止梯度爆炸
    5. 日志记录：loss、学习率、耗时等
    6. 模型保存：定期检查点
    """
    for step, (input_ids, labels) in enumerate(loader):
        # 数据移到GPU
        input_ids = input_ids.to(device)
        labels = labels.to(device)
        
        # 动态学习率调度（余弦退火）
        lr = get_lr(
            current_step=epoch * iters + step,
            total_steps=args.epochs * iters,
            lr=args.learning_rate
        )
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        
        # 混合精度前向传播
        with autocast_ctx:
            res = model(input_ids, labels=labels)
            loss = res.loss + res.aux_loss  # 包含MoE辅助损失
            loss = loss / args.accumulation_steps  # 梯度累积
        
        # 反向传播（累积）
        scaler.scale(loss).backward()
        
        # 每accumulation_steps步更新一次参数
        if step % args.accumulation_steps == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

# 学习率调度函数（余弦退火）
def get_lr(current_step, total_steps, lr):
    """
    余弦退火学习率
    
    公式：lr_t = lr * (0.1 + 0.45 * (1 + cos(π * t / T)))
    
    特点：
    - 初始值约为0.55*lr
    - 逐渐升高到lr
    - 最后降低到0.1*lr
    - 平滑的学习率变化，有利于收敛
    """
    return lr * (0.1 + 0.45 * (1 + math.cos(math.pi * current_step / total_steps)))
```

**训练配置示例**：
```bash
python trainer/train_pretrain.py \
    --epochs 2 \
    --batch_size 32 \
    --learning_rate 5e-4 \
    --max_seq_len 340 \
    --hidden_size 768 \
    --num_hidden_layers 8 \
    --use_moe 0 \
    --dtype bfloat16 \
    --accumulation_steps 8 \
    --use_compile 1  # torch.compile加速
```

#### 3.2 train_full_sft.py - 监督微调

```python
# 与预训练类似，但使用SFTDataset
# 关键区别：
# 1. 仅对assistant部分计算loss
# 2. 使用对话格式数据
# 3. 支持Tool Use和Reasoning
```

#### 3.3 train_lora.py - LoRA微调

```python
class LoRA(nn.Module):
    """
    LoRA (Low-Rank Adaptation) 微调
    
    原理：
    - 冻结预训练权重W
    - 添加低秩适配器：ΔW = B @ A
    - 总输出：y = x @ W + x @ B @ A
    - 参数量：远小于全参数微调
    
    优势：
    - 参数少：通常1-2% of original
    - 训练快：更新少量参数
    - 可组合：不同任务的LoRA可以叠加
    
    配置示例：
    - rank: 8 或 16
    - alpha: 16 或 32（缩放因子）
    """
    def __init__(self, in_features, out_features, rank=8, alpha=16):
        self.lora_A = nn.Linear(in_features, rank, bias=False)
        self.lora_B = nn.Linear(rank, out_features, bias=False)
        self.scaling = alpha / rank
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)
    
    def forward(self, x):
        return x + (x @ self.lora_A.weight.T @ self.lora_B.weight.T) * self.scaling
```

---

### 4. trainer_utils.py - 训练工具

```python
def get_model_params(model, config):
    """
    计算模型参数量
    
    区分：
    - 总参数量
    - 激活参数量（MoE模型中实际使用的参数）
    
    输出示例：
    Model Params: 64.50M-A32.25M  （总64.5M，激活32.25M）
    """

def get_lr(current_step, total_steps, lr):
    """余弦退火学习率调度"""

def init_distributed_mode():
    """
    初始化分布式训练
    
    检查环境变量：
    - RANK: 全局rank
    - LOCAL_RANK: 本地rank
    - WORLD_SIZE: 总进程数
    
    支持：
    - 单卡训练
    - DDP多卡训练
    - DeepSpeed集成
    """

def setup_seed(seed):
    """设置随机种子，保证可复现"""

def lm_checkpoint(lm_config, weight, model, optimizer, epoch, step, wandb, save_dir):
    """
    保存检查点
    
    保存内容：
    1. model.pth：模型权重（半精度节省空间）
    2. model_resume.pth：完整恢复所需
       - 模型权重
       - 优化器状态
       - epoch/step（继续训练）
       - wandb ID（继续日志记录）
    """
```

---

### 5. serve_openai_api.py - 推理服务

```python
class ChatRequest(BaseModel):
    """
    OpenAI兼容的请求格式
    
    支持功能：
    - 流式输出：stream=True
    - 工具调用：tools参数
    - 思考过程：open_thinking=True
    - 长生成：max_tokens自定义
    """
    model: str
    messages: list          # [{"role": "user", "content": "..."}, ...]
    temperature: float = 0.7
    top_p: float = 0.92
    max_tokens: int = 8192
    stream: bool = True
    tools: list = []
    open_thinking: bool = False

class CustomStreamer(TextStreamer):
    """
    自定义流式输出器
    
    功能：
    - token逐个推送到队列
    - 支持实时流输出（SSE）
    - 兼容WebSocket和HTTP流式接口
    """

def init_model(args):
    """
    初始化模型
    
    支持：
    1. MiniMind本地模型
    2. HuggingFace Hub模型
    3. LoRA权重加载
    """
    tokenizer = AutoTokenizer.from_pretrained(args.load_from)
    if 'model' in args.load_from:
        model = MiniMindForCausalLM(config)
        model.load_state_dict(torch.load(ckp))
        if args.lora_weight != 'None':
            apply_lora(model)
            load_lora(model, lora_path)
    else:
        model = AutoModelForCausalLM.from_pretrained(args.load_from)
    return model.half().eval().to(device), tokenizer

# API端点
@app.post("/v1/chat/completions")
async def chat_completions(request: ChatRequest):
    """
    兼容OpenAI API的聊天接口
    
    示例：
    curl -X POST http://localhost:8000/v1/chat/completions \
        -H "Content-Type: application/json" \
        -d '{
            "model": "minimind",
            "messages": [{"role": "user", "content": "你好"}],
            "stream": true
        }'
    """
    # 应用chat template
    prompt = tokenizer.apply_chat_template(request.messages, tokenize=False)
    
    # 推理
    if request.stream:
        # 流式生成
        return StreamingResponse(stream_generator(prompt))
    else:
        # 一次性返回
        output = model.generate(prompt, max_length=request.max_tokens)
        return {"choices": [{"message": {"content": output}}]}
```

---

## 关键算法

### 1. 梯度累积 (Gradient Accumulation)

```python
# 问题：显存不足，无法使用大batch size
# 解决：多个小batch的梯度相加，然后统一更新

# 配置：accumulation_steps = 8
for step in range(num_steps):
    loss = loss / accumulation_steps
    loss.backward()  # 梯度累积
    
    if step % accumulation_steps == 0:
        optimizer.step()  # 更新参数
        optimizer.zero_grad()

# 效果：8个batch_size=4的累积 = batch_size=32的效果
```

### 2. 混合精度训练 (Mixed Precision)

```python
# float32:  4字节/数字，精度高，显存多
# float16:  2字节/数字，精度低，易下溢
# bfloat16: 2字节/数字，精度低但范围大，不易下溢（推荐）

# 使用：
with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
    output = model(input)
    loss = compute_loss(output, target)

# GradScaler自动缩放梯度防止下溢
scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```

### 3. FlashAttention

```python
# 标准注意力：O(N²)内存，保存完整注意力矩阵
# FlashAttention：O(N)内存，分块计算，减少GPU显存I/O

# 自动使用（PyTorch 2.0+）：
output = F.scaled_dot_product_attention(q, k, v, is_causal=True)
```

### 4. KV缓存 (推理优化)

```python
# 问题：生成每个token都要重新计算所有历史token的K,V
# 解决：保存历史K,V，新token只计算自己的K,V

# 训练：不使用cache，标准注意力
# 推理：使用cache，大幅加速
past_key_value = None
for generated_token in generation:
    output, past_key_value = model(input_id, past_key_value=past_key_value, use_cache=True)
```

---

## 数据流示例

### 预训练流程

```
原始文本
  ↓
分词器 → token IDs: [101, 2054, 1045, ...]
  ↓
添加特殊标记 → [BOS] + tokens + [EOS]
  ↓
填充至max_length → [BOS, ..., EOS, PAD, PAD, ...]
  ↓
创建标签（mask padding） → [-100, ..., token_id, -100, -100, ...]
  ↓
模型前向传播
input_ids → embedding → [TransformerBlock] × 8 → lm_head → logits
  ↓
计算损失（仅非-100位置）
loss = cross_entropy(logits[i], labels[i]) for i where labels[i] != -100
```

### SFT流程

```
对话数据
{
  "conversations": [
    {"role": "system", "content": "你是AI助手"},
    {"role": "user", "content": "用户问题"},
    {"role": "assistant", "content": "AI回答"}
  ]
}
  ↓
应用chat_template → prompt文本
<s>system
你是AI助手
</s>

<s>user
用户问题
</s>

<s>assistant
AI回答
</s>
  ↓
分词 → token IDs
  ↓
生成标签（仅对assistant部分）
[-100, -100, ..., token_id, token_id, ..., -100, ...]
              ↑                           ↑
            user部分                   assistant部分
  ↓
计算损失（仅assistant部分）
```

---

## 使用指南

### 1. 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 预训练
python trainer/train_pretrain.py \
    --epochs 2 \
    --batch_size 32 \
    --hidden_size 768 \
    --num_hidden_layers 8

# 3. 监督微调
python trainer/train_full_sft.py \
    --from_weight pretrain_768 \
    --epochs 3 \
    --batch_size 16

# 4. LoRA微调（参数高效）
python trainer/train_lora.py \
    --from_weight full_sft_768 \
    --lora_rank 8

# 5. 启动API服务
python scripts/serve_openai_api.py \
    --load_from model \
    --weight pretrain_768

# 6. 测试API
curl -X POST http://localhost:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "minimind",
        "messages": [{"role": "user", "content": "你好"}],
        "stream": true
    }'
```

### 2. 多卡训练

```bash
# DDP分布式训练（2张GPU）
torchrun --nproc_per_node 2 trainer/train_pretrain.py \
    --batch_size 16  # 实际batch_size = 16 * 2 = 32
```

### 3. 关键超参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| hidden_size | 768 | 隐藏层维度 |
| num_hidden_layers | 8 | 变换器层数 |
| num_attention_heads | 8 | 注意力头数 |
| num_key_value_heads | 4 | KV头数（GQA优化） |
| max_seq_len | 340 | 训练序列长度 |
| batch_size | 32 | 批次大小 |
| learning_rate | 5e-4 | 初始学习率 |
| accumulation_steps | 8 | 梯度累积步数 |
| use_moe | 0 | 是否使用MoE |
| use_compile | 1 | 是否使用torch.compile |

### 4. 输出文件

```
out/
├── pretrain_768.pth          # 预训练模型权重
├── pretrain_768_resume.pth   # 预训练恢复检查点
├── full_sft_768.pth          # SFT模型权重
├── lora/
│   └── lora_768.pth          # LoRA权重
└── checkpoints/
    └── ...                    # 训练检查点
```

---

## 总结

**MiniMind** 是一个优秀的学习项目，展现了：

1. **简洁的模型架构**：RMSNorm、RoPE、GQA等现代设计
2. **完整的训练流程**：从预训练到各种微调方法
3. **生产级别的代码质量**：支持分布式训练、混合精度、梯度检查点等
4. **易于扩展**：支持MoE、Tool Use、Reasoning等高级特性
5. **教学友好**：代码注释清晰，适合学习LLM原理

通过学习本项目，可以深入理解现代大语言模型的每一个细节！

import math, torch, torch.nn.functional as F
from torch import nn
from transformers.activations import ACT2FN                       # 按名字('silu')取激活函数的字典
from transformers import PreTrainedModel, GenerationMixin, PretrainedConfig  # HF 标准外壳：保存/加载/生成接口
from transformers.modeling_outputs import MoeCausalLMOutputWithPast          # 标准输出容器(含 loss/logits/kv/aux_loss)

# 🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏
#                                     MiniMind Config
# 🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏
# 这个类集中存放所有超参数。继承 PretrainedConfig 后即可被 save_pretrained / from_pretrained 序列化。
class MiniMindConfig(PretrainedConfig):
    model_type = "minimind"
    def __init__(self, hidden_size=768, num_hidden_layers=8, use_moe=False, **kwargs):
        super().__init__(**kwargs)
        # —— 决定模型规模的三大件 ——
        self.hidden_size = hidden_size              # 每个 token 向量的维度(模型"宽度")
        self.num_hidden_layers = num_hidden_layers  # 堆叠多少个 Block(模型"深度")
        self.use_moe = use_moe                      # FFN 用普通版还是 MoE 版
        # —— 其余通用超参 ——
        self.dropout = kwargs.get("dropout", 0.0)
        self.vocab_size = kwargs.get("vocab_size", 6400)        # 词表很小，所以模型也小
        self.bos_token_id = kwargs.get("bos_token_id", 1)       # 句首特殊 token
        self.eos_token_id = kwargs.get("eos_token_id", 2)       # 句尾特殊 token
        self.flash_attn = kwargs.get("flash_attn", True)        # 是否启用 FlashAttention(SDPA)
        self.num_attention_heads = kwargs.get("num_attention_heads", 8)   # Q 头数
        self.num_key_value_heads = kwargs.get("num_key_value_heads", 4)   # KV 头数 < Q 头数 → GQA
        self.head_dim = kwargs.get("head_dim", self.hidden_size // self.num_attention_heads)  # 每头维度=768/8=96
        self.hidden_act = kwargs.get("hidden_act", 'silu')      # SwiGLU 里的激活函数
        # FFN 中间维 ≈ hidden×π，再向上取整到 64 的倍数(对齐硬件，跑得快)。768×π≈2412 → 2432
        self.intermediate_size = kwargs.get("intermediate_size", math.ceil(hidden_size * math.pi / 64) * 64)
        self.max_position_embeddings = kwargs.get("max_position_embeddings", 32768)  # RoPE 预计算的最大位置数
        self.rms_norm_eps = kwargs.get("rms_norm_eps", 1e-6)    # RMSNorm 防除零的 ε
        self.rope_theta = kwargs.get("rope_theta", 1e6)         # RoPE 基频(越大，长程衰减越慢)
        self.inference_rope_scaling = kwargs.get("inference_rope_scaling", False)  # 是否启用长文本外推
        # YaRN 长度外推配置(仅推理时用)；inference_rope_scaling=False 时整个为 None，初学可忽略
        self.rope_scaling = {
            "beta_fast": 32,
            "beta_slow": 1,
            "factor": 16,
            "original_max_position_embeddings": 2048,
            "attention_factor": 1.0,
            "type": "yarn"
        } if self.inference_rope_scaling else None
        ### MoE 专属配置(use_moe=False 时全部忽略)
        self.num_experts = kwargs.get("num_experts", 4)             # 专家总数
        self.num_experts_per_tok = kwargs.get("num_experts_per_tok", 1)  # 每个 token 实际激活几个专家(top-k)
        self.moe_intermediate_size = kwargs.get("moe_intermediate_size", self.intermediate_size)  # 每个专家的 FFN 中间维
        self.norm_topk_prob = kwargs.get("norm_topk_prob", True)   # 是否对 top-k 路由权重归一化
        self.router_aux_loss_coef = kwargs.get("router_aux_loss_coef", 5e-4)  # 负载均衡辅助损失系数

# 🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏
#                                     MiniMind Model
# 🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏
# RMSNorm：现代 LLM 的归一化。相比 LayerNorm 不减均值(无中心化)，只按"均方根"缩放，更快且效果不差。
class RMSNorm(torch.nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))   # 可学习的逐维缩放，初始全 1(起步时≈纯归一化)

    def norm(self, x):
        # x.pow(2).mean(-1) 是沿特征维的均方值；rsqrt(·) 取 1/√(均方+ε)；再逐元素乘 → 把向量缩放到 RMS=1
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        # 关键：先 .float() 升到 fp32 再归一化(平方和数值敏感，避免 bf16/fp16 溢出)，算完 .type_as 转回原精度
        return (self.weight * self.norm(x.float())).type_as(x)

# 预计算 RoPE 旋转所需的 cos/sin 表。dim=head_dim，end=最大位置数。返回两张 [end, dim] 的表。
def precompute_freqs_cis(dim: int, end: int = int(32 * 1024), rope_base: float = 1e6, rope_scaling: dict = None):
    # 每对相邻维度共享一个旋转频率：θ_i = 1/base^(2i/dim)，低维转得快、高维转得慢
    freqs, attn_factor = 1.0 / (rope_base ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim)), 1.0
    if rope_scaling is not None: # YaRN 长度外推：f'(i) = f(i)((1-γ) + γ/s)，γ∈[0,1] 是线性 ramp(初学可跳过整段)
        orig_max, factor, beta_fast, beta_slow, attn_factor = (
            rope_scaling.get("original_max_position_embeddings", 2048), rope_scaling.get("factor", 16),
            rope_scaling.get("beta_fast", 32.0), rope_scaling.get("beta_slow", 1.0), rope_scaling.get("attention_factor", 1.0)
        )
        if end / orig_max > 1.0:
            # 按波长把维度分成"高频不缩放/低频全缩放/中间线性过渡"三段，只压缩低频以实现外推
            inv_dim = lambda b: (dim * math.log(orig_max / (b * 2 * math.pi))) / (2 * math.log(rope_base))
            low, high = max(math.floor(inv_dim(beta_fast)), 0), min(math.ceil(inv_dim(beta_slow)), dim // 2 - 1)
            ramp = torch.clamp((torch.arange(dim // 2, device=freqs.device).float() - low) / max(high - low, 0.001), 0, 1)
            freqs = freqs * (1 - ramp + ramp / factor)
    t = torch.arange(end, device=freqs.device)        # 位置序号 0,1,...,end-1
    freqs = torch.outer(t, freqs).float()             # 外积 → [end, dim/2]，每个(位置,频率)的旋转角度
    # 拼成 [end, dim]：前后两半相同，配合下面 rotate_half 实现"成对旋转"
    freqs_cos = torch.cat([torch.cos(freqs), torch.cos(freqs)], dim=-1) * attn_factor
    freqs_sin = torch.cat([torch.sin(freqs), torch.sin(freqs)], dim=-1) * attn_factor
    return freqs_cos, freqs_sin

# 把 RoPE 旋转应用到 Q、K 上。形状不变，只改数值(把位置信息"旋转"进向量)。
def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    # rotate_half：把向量后半段取负、前半段挪到后面 → 等价于复数乘 i，配合 cos/sin 实现二维旋转
    def rotate_half(x): return torch.cat((-x[..., x.shape[-1] // 2:], x[..., : x.shape[-1] // 2]), dim=-1)
    # 旋转公式：x' = x·cos + rotate_half(x)·sin。unsqueeze(1) 让 cos/sin 在"头"维上广播
    q_embed = ((q * cos.unsqueeze(unsqueeze_dim)) + (rotate_half(q) * sin.unsqueeze(unsqueeze_dim))).to(q.dtype)
    k_embed = ((k * cos.unsqueeze(unsqueeze_dim)) + (rotate_half(k) * sin.unsqueeze(unsqueeze_dim))).to(k.dtype)
    return q_embed, k_embed

# GQA 核心：把 KV 的每个头复制 n_rep 份，凑成和 Q 一样多的头，好一一配对。
def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    bs, slen, num_key_value_heads, head_dim = x.shape
    if n_rep == 1: return x                            # MHA 情形(KV头=Q头)无需复制
    # 用 expand 做视图广播(不真正拷贝内存)，再 reshape 把头数从 kv_heads 扩到 kv_heads*n_rep
    return (x[:, :, :, None, :].expand(bs, slen, num_key_value_heads, n_rep, head_dim).reshape(bs, slen, num_key_value_heads * n_rep, head_dim))

# 自注意力层：GQA + QK-Norm + RoPE + (Flash 或手写)注意力。进出形状都是 [B, T, hidden]。
class Attention(nn.Module):
    def __init__(self, config: MiniMindConfig):
        super().__init__()
        self.num_key_value_heads = config.num_attention_heads if config.num_key_value_heads is None else config.num_key_value_heads
        self.n_local_heads = config.num_attention_heads   # Q 头数=8
        self.n_local_kv_heads = self.num_key_value_heads   # KV 头数=4
        self.n_rep = self.n_local_heads // self.n_local_kv_heads  # 每个 KV 头被几个 Q 头共享=2
        self.head_dim = config.head_dim
        self.is_causal = True                              # 因果(只能看左边)
        # 注意 Q 投到 8*96=768 维，但 K/V 只投到 4*96=384 维 —— GQA 省参数/省 KV cache 的源头
        self.q_proj = nn.Linear(config.hidden_size, config.num_attention_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(config.num_attention_heads * self.head_dim, config.hidden_size, bias=False)  # 输出投影回 hidden
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)   # QK-Norm：对每个头的 Q 再归一化
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)   # QK-Norm：对每个头的 K 再归一化(防 logits 爆炸)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.dropout = config.dropout
        self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention') and config.flash_attn  # 能否用 SDPA

    def forward(self, x, position_embeddings, past_key_value=None, use_cache=False, attention_mask=None):
        bsz, seq_len, _ = x.shape
        xq, xk, xv = self.q_proj(x), self.k_proj(x), self.v_proj(x)   # ① 投影：xq[B,T,768]  xk/xv[B,T,384]
        xq = xq.view(bsz, seq_len, self.n_local_heads, self.head_dim)     # ② 拆头：xq → [B,T,8,96]
        xk = xk.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)  #         xk → [B,T,4,96]
        xv = xv.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)  #         xv → [B,T,4,96]
        xq, xk = self.q_norm(xq), self.k_norm(xk)        # ③ QK-Norm，形状不变
        cos, sin = position_embeddings
        xq, xk = apply_rotary_pos_emb(xq, xk, cos, sin)  # ④ RoPE 旋转，形状不变；位置信息在此注入
        if past_key_value is not None:                   # 推理时拼接历史 KV(KV cache)，prefill 阶段为 None
            xk = torch.cat([past_key_value[0], xk], dim=1)
            xv = torch.cat([past_key_value[1], xv], dim=1)
        past_kv = (xk, xv) if use_cache else None        # 缓存本步 KV 供下一步复用
        # ⑤ GQA 复制 + 转置：把头维提到前面 [B,8,T,96]；repeat_kv 把 KV 的 4 头扩成 8 头
        xq, xk, xv = (xq.transpose(1, 2), repeat_kv(xk, self.n_rep).transpose(1, 2), repeat_kv(xv, self.n_rep).transpose(1, 2))
        # ⑥-A 走 FlashAttention(SDPA)：训练/长序列且无自定义 mask 时走这条，速度快、省显存
        if self.flash and (seq_len > 1) and (not self.is_causal or past_key_value is None) and (attention_mask is None or torch.all(attention_mask == 1)):
            output = F.scaled_dot_product_attention(xq, xk, xv, dropout_p=self.dropout if self.training else 0.0, is_causal=self.is_causal)
        else:
            # ⑥-B 手写注意力(可读版/兼容自定义 mask)：scores[B,8,T,T] → softmax → @V
            scores = (xq @ xk.transpose(-2, -1)) / math.sqrt(self.head_dim)        # 缩放点积
            if self.is_causal: scores[:, :, :, -seq_len:] += torch.full((seq_len, seq_len), float("-inf"), device=scores.device).triu(1)  # 上三角置 -inf(因果掩码)
            if attention_mask is not None: scores += (1.0 - attention_mask.unsqueeze(1).unsqueeze(2)) * -1e9  # padding 掩码
            output = self.attn_dropout(F.softmax(scores.float(), dim=-1).type_as(xq)) @ xv
        output = output.transpose(1, 2).reshape(bsz, seq_len, -1)    # ⑦ 合并多头 [B,8,T,96] → [B,T,768]
        output = self.resid_dropout(self.o_proj(output))             #    输出投影回 hidden，形状=输入
        return output, past_kv

# 普通 FFN：SwiGLU 门控版。三个 Linear：gate/up 升维、down 降维，gate 经激活后作为"门"调制 up。
class FeedForward(nn.Module):
    def __init__(self, config: MiniMindConfig, intermediate_size: int = None):
        super().__init__()
        intermediate_size = intermediate_size or config.intermediate_size
        self.gate_proj = nn.Linear(config.hidden_size, intermediate_size, bias=False)  # 门控分支
        self.down_proj = nn.Linear(intermediate_size, config.hidden_size, bias=False)  # 降回 hidden
        self.up_proj = nn.Linear(config.hidden_size, intermediate_size, bias=False)    # 数值分支
        self.act_fn = ACT2FN[config.hidden_act]          # silu

    def forward(self, x):
        # SwiGLU：down( silu(gate(x)) * up(x) )。门控让网络能逐元素地"选择性放行"，比 ReLU-FFN 表达力更强
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

# MoE 版 FFN：用一个 gate(路由器)给每个 token 选 top-k 个专家，只让被选中的专家参与计算。
class MOEFeedForward(nn.Module):
    def __init__(self, config: MiniMindConfig):
        super().__init__()
        self.config = config
        self.gate = nn.Linear(config.hidden_size, config.num_experts, bias=False)  # 路由器：给每个专家打分
        self.experts = nn.ModuleList([FeedForward(config, intermediate_size=config.moe_intermediate_size) for _ in range(config.num_experts)])  # N 个独立 FFN
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        batch_size, seq_len, hidden_dim = x.shape
        x_flat = x.view(-1, hidden_dim)                  # 摊平成 [B*T, hidden]，按 token 路由
        scores = F.softmax(self.gate(x_flat), dim=-1)    # 每个 token 对所有专家的概率
        topk_weight, topk_idx = torch.topk(scores, k=self.config.num_experts_per_tok, dim=-1, sorted=False)  # 选 top-k 专家
        if self.config.norm_topk_prob: topk_weight = topk_weight / (topk_weight.sum(dim=-1, keepdim=True) + 1e-20)  # 权重归一化
        y = torch.zeros_like(x_flat)
        for i, expert in enumerate(self.experts):        # 逐专家：把路由到它的 token 收集起来一起算
            mask = (topk_idx == i)
            if mask.any():
                token_idx = mask.any(dim=-1).nonzero().flatten()         # 哪些 token 选了专家 i
                weight = topk_weight[mask].view(-1, 1)                    # 对应的路由权重
                y.index_add_(0, token_idx, (expert(x_flat[token_idx]) * weight).to(y.dtype))  # 加权累加回结果
            elif self.training:
                y[0, 0] += 0 * sum(p.sum() for p in expert.parameters())  # 没被选中的专家也"碰一下"参数，确保 DDP 梯度同步
        if self.training and self.config.router_aux_loss_coef > 0:
            # 负载均衡辅助损失：鼓励路由把 token 均匀分给各专家，避免少数专家被挤爆
            load = F.one_hot(topk_idx, self.config.num_experts).float().mean(0)
            self.aux_loss = (load * scores.mean(0)).sum() * self.config.num_experts * self.config.router_aux_loss_coef
        else:
            self.aux_loss = scores.new_zeros(1).squeeze()
        return y.view(batch_size, seq_len, hidden_dim)   # 还原形状

# 一个 Transformer 层 = 两个 Pre-Norm 残差子层(注意力 + FFN)。
class MiniMindBlock(nn.Module):
    def __init__(self, layer_id: int, config: MiniMindConfig):
        super().__init__()
        self.self_attn = Attention(config)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)           # 注意力前的 norm
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)  # FFN 前的 norm
        self.mlp = FeedForward(config) if not config.use_moe else MOEFeedForward(config)       # 按配置选普通/MoE FFN

    def forward(self, hidden_states, position_embeddings, past_key_value=None, use_cache=False, attention_mask=None):
        # 子层①：x = x + Attention(Norm(x))  —— Pre-Norm：残差是"干净"的原始 x，梯度可直通
        residual = hidden_states
        hidden_states, present_key_value = self.self_attn(
            self.input_layernorm(hidden_states), position_embeddings,
            past_key_value, use_cache, attention_mask
        )
        hidden_states += residual
        # 子层②：x = x + FFN(Norm(x))
        hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
        return hidden_states, present_key_value

# 模型主干：词嵌入 → 堆 N 个 Block → 末尾 RMSNorm。不含输出头。
class MiniMindModel(nn.Module):
    def __init__(self, config: MiniMindConfig):
        super().__init__()
        self.config = config
        self.vocab_size, self.num_hidden_layers = config.vocab_size, config.num_hidden_layers
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)  # token id → 向量
        self.dropout = nn.Dropout(config.dropout)
        self.layers = nn.ModuleList([MiniMindBlock(l, config) for l in range(self.num_hidden_layers)])  # N 层 Block
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)         # 最终归一化
        # 预计算 RoPE 表，注册为 buffer(随模型搬到 GPU，但不算参数、不存进权重文件)
        freqs_cos, freqs_sin = precompute_freqs_cis(dim=config.head_dim, end=config.max_position_embeddings, rope_base=config.rope_theta, rope_scaling=config.rope_scaling)
        self.register_buffer("freqs_cos", freqs_cos, persistent=False)
        self.register_buffer("freqs_sin", freqs_sin, persistent=False)

    def forward(self, input_ids, attention_mask=None, past_key_values=None, use_cache=False, **kwargs):
        batch_size, seq_length = input_ids.shape
        if hasattr(past_key_values, 'layers'): past_key_values = None        # 兼容新版 transformers 传入的 Cache 对象
        past_key_values = past_key_values or [None] * len(self.layers)        # 每层一份 KV 缓存槽位
        start_pos = past_key_values[0][0].shape[1] if past_key_values[0] is not None else 0  # 已缓存长度=当前起始位置
        hidden_states = self.dropout(self.embed_tokens(input_ids))           # [B,T] → [B,T,hidden]
        # 按当前 token 的绝对位置切出对应的 RoPE 表(KV cache 时 start_pos>0)
        position_embeddings = (self.freqs_cos[start_pos:start_pos + seq_length], self.freqs_sin[start_pos:start_pos + seq_length])
        presents = []
        for layer, past_key_value in zip(self.layers, past_key_values):      # 逐层前向，形状始终 [B,T,hidden]
            hidden_states, present = layer(
                hidden_states,
                position_embeddings,
                past_key_value=past_key_value,
                use_cache=use_cache,
                attention_mask=attention_mask
            )
            presents.append(present)
        hidden_states = self.norm(hidden_states)
        # 汇总所有 MoE 层的辅助损失(非 MoE 时为 0)
        aux_loss = sum([l.mlp.aux_loss for l in self.layers if isinstance(l.mlp, MOEFeedForward)], hidden_states.new_zeros(1).squeeze())
        return hidden_states, presents, aux_loss

# 完整因果语言模型 = 主干 + lm_head 输出头 + 损失/生成。继承 HF 两个 Mixin 以接入生态。
class MiniMindForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = MiniMindConfig
    def __init__(self, config: MiniMindConfig = None):
        self.config = config or MiniMindConfig()
        super().__init__(self.config)
        self.model = MiniMindModel(self.config)
        self.lm_head = nn.Linear(self.config.hidden_size, self.config.vocab_size, bias=False)  # hidden → 词表打分
        self.model.embed_tokens.weight = self.lm_head.weight    # 权重绑定：输入嵌入与输出头共享权重，省~490万参数

    def forward(self, input_ids, attention_mask=None, past_key_values=None, use_cache=False, logits_to_keep=0, labels=None, **kwargs):
        hidden_states, past_key_values, aux_loss = self.model(input_ids, attention_mask, past_key_values, use_cache, **kwargs)
        # logits_to_keep：生成时只需算最后几个位置的 logits，省计算(0=全算)
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :])
        loss = None
        if labels is not None:
            # 因果 LM 的"错位一格"：用第 t 位预测第 t+1 位。x 去掉最后一位，y 去掉第一位
            x, y = logits[..., :-1, :].contiguous(), labels[..., 1:].contiguous()
            loss = F.cross_entropy(x.view(-1, x.size(-1)), y.view(-1), ignore_index=-100)  # -100 的位置不计损失(padding/prompt)
        return MoeCausalLMOutputWithPast(loss=loss, aux_loss=aux_loss, logits=logits, past_key_values=past_key_values, hidden_states=hidden_states)

    # 自定义自回归生成(逐 token 采样)。带 KV cache，比 HF 默认 generate 更精简可控。
    # https://github.com/jingyaogong/minimind/discussions/611
    @torch.inference_mode()
    def generate(self, inputs=None, attention_mask=None, max_new_tokens=8192, temperature=0.85, top_p=0.85, top_k=50, eos_token_id=2, streamer=None, use_cache=True, num_return_sequences=1, do_sample=True, repetition_penalty=1.0, **kwargs):
        input_ids = kwargs.pop("input_ids", inputs).repeat(num_return_sequences, 1)  # 支持一次生成多条
        attention_mask = attention_mask.repeat(num_return_sequences, 1) if attention_mask is not None else None
        past_key_values = kwargs.pop("past_key_values", None)
        finished = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)  # 每条序列是否已生成 EOS
        if streamer: streamer.put(input_ids.cpu())
        for _ in range(max_new_tokens):
            past_len = past_key_values[0][0].shape[1] if past_key_values else 0   # 已缓存长度
            # 关键：有 KV cache 时只把"新 token"喂进去(input_ids[:, past_len:])，历史靠缓存复用
            outputs = self.forward(input_ids[:, past_len:], attention_mask, past_key_values, use_cache=use_cache, **kwargs)
            attention_mask = torch.cat([attention_mask, attention_mask.new_ones(attention_mask.shape[0], 1)], -1) if attention_mask is not None else None
            logits = outputs.logits[:, -1, :] / temperature      # 取最后一位的 logits，温度缩放(越大越随机)
            if repetition_penalty != 1.0:                        # 重复惩罚：压低已出现 token 的分数
                for i in range(input_ids.shape[0]): logits[i, torch.unique(input_ids[i])] /= repetition_penalty
            if top_k > 0:                                        # top-k：只保留分数最高的 k 个候选
                logits[logits < torch.topk(logits, top_k)[0][..., -1, None]] = -float('inf')
            if top_p < 1.0:                                      # top-p(核采样)：保留累积概率达 p 的最小候选集
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                mask = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1) > top_p
                mask[..., 1:], mask[..., 0] = mask[..., :-1].clone(), 0   # 右移一位，保证至少保留 top-1
                logits[mask.scatter(1, sorted_indices, mask)] = -float('inf')
            # 采样(多项式)或贪心(argmax)取下一个 token
            next_token = torch.multinomial(torch.softmax(logits, dim=-1), num_samples=1) if do_sample else torch.argmax(logits, dim=-1, keepdim=True)
            if eos_token_id is not None: next_token = torch.where(finished.unsqueeze(-1), next_token.new_full((next_token.shape[0], 1), eos_token_id), next_token)  # 已结束的序列只补 EOS
            input_ids = torch.cat([input_ids, next_token], dim=-1)   # 追加到序列末尾
            past_key_values = outputs.past_key_values if use_cache else None
            if streamer: streamer.put(next_token.cpu())              # 流式输出
            if eos_token_id is not None:
                finished |= next_token.squeeze(-1).eq(eos_token_id)  # 标记生成了 EOS 的序列
                if finished.all(): break                             # 全部结束则提前停止
        if streamer: streamer.end()
        if kwargs.get("return_kv"): return {'generated_ids': input_ids, 'past_kv': past_key_values}
        return input_ids

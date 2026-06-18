import torch
from model.model_minimind import (MiniMindConfig, Attention,
                                   precompute_freqs_cis, apply_rotary_pos_emb, repeat_kv)

cfg = MiniMindConfig()                      # hidden=768, Q=8, KV=4, head_dim=96
attn = Attention(cfg).eval()
print(f"配置: hidden={cfg.hidden_size}, Q头={cfg.num_attention_heads}, "
      f"KV头={cfg.num_key_value_heads}, head_dim={cfg.head_dim}, n_rep={attn.n_rep}\n")

x = torch.randn(1, 10, 768)
print(f"输入 x                : {list(x.shape)}")

xq, xk, xv = attn.q_proj(x), attn.k_proj(x), attn.v_proj(x)
print(f"① 投影后  xq          : {list(xq.shape)}   xk/xv: {list(xk.shape)}")

bsz, seq_len = 1, 10
xq = xq.view(bsz, seq_len, attn.n_local_heads, attn.head_dim)
xk = xk.view(bsz, seq_len, attn.n_local_kv_heads, attn.head_dim)
xv = xv.view(bsz, seq_len, attn.n_local_kv_heads, attn.head_dim)
print(f"② 拆头后  xq          : {list(xq.shape)}   xk/xv: {list(xk.shape)}")

xq, xk = attn.q_norm(xq), attn.k_norm(xk)
print(f"③ QK-Norm xq          : {list(xq.shape)}   xk:    {list(xk.shape)}")

cos, sin = precompute_freqs_cis(dim=96, end=10, rope_base=cfg.rope_theta)
xq, xk = apply_rotary_pos_emb(xq, xk, cos, sin)
print(f"④ RoPE后  xq          : {list(xq.shape)}   xk:    {list(xk.shape)}   (cos/sin: {list(cos.shape)})")

xq_t = xq.transpose(1, 2)
xk_t = repeat_kv(xk, attn.n_rep).transpose(1, 2)
xv_t = repeat_kv(xv, attn.n_rep).transpose(1, 2)
print(f"⑤ GQA复制 xq          : {list(xq_t.shape)}   xk/xv: {list(xk_t.shape)}  ← 4头被复制成8头")

scores = (xq_t @ xk_t.transpose(-2, -1)) / (96 ** 0.5)
print(f"⑥ 注意力  scores      : {list(scores.shape)}  (每个头一张10x10注意力图)")
out = torch.softmax(scores, -1) @ xv_t
print(f"          output      : {list(out.shape)}")

out = out.transpose(1, 2).reshape(bsz, seq_len, -1)
out = attn.o_proj(out)
print(f"⑦ 合并+投影 output    : {list(out.shape)}   ← 回到输入形状！")

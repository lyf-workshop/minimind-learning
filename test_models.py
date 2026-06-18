import time, torch, warnings
from transformers import AutoTokenizer
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
warnings.filterwarnings('ignore')

device = 'cuda'
tok = AutoTokenizer.from_pretrained('model')

def load(weight):
    m = MiniMindForCausalLM(MiniMindConfig(hidden_size=768, num_hidden_layers=8))
    m.load_state_dict(torch.load(f'out/{weight}_768.pth', map_location=device), strict=True)
    n = sum(p.numel() for p in m.parameters())
    return m.half().eval().to(device), n

def chat(m, weight, prompt):
    if 'pretrain' in weight:
        text = tok.bos_token + prompt
    else:
        text = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                       tokenize=False, add_generation_prompt=True)
    inp = tok(text, return_tensors="pt").to(device)
    st = time.time()
    out = m.generate(inputs=inp["input_ids"], attention_mask=inp["attention_mask"],
                     max_new_tokens=256, do_sample=True, top_p=0.95, temperature=0.85,
                     pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
    resp = tok.decode(out[0][len(inp["input_ids"][0]):], skip_special_tokens=True)
    spd = (len(out[0]) - len(inp["input_ids"][0])) / (time.time() - st)
    return resp, spd

prompts = ['你是谁？', '为什么天空是蓝色的？', '请用Python写一个计算斐波那契数列的函数']

for w in ['pretrain', 'full_sft', 'dpo', 'grpo']:
    m, n = load(w)
    print(f"\n{'='*70}\n### {w}_768.pth  (参数量: {n/1e6:.1f}M)\n{'='*70}")
    for p in prompts:
        r, s = chat(m, w, p)
        print(f"\n💬 {p}\n🧠 {r}\n   [{s:.1f} tok/s]")
    del m
    torch.cuda.empty_cache()

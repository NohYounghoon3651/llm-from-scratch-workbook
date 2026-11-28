import math, torch, tiktoken, torch.nn as nn, torch.nn.functional as F, numpy as np
from previous_chapters import GPTModel, generate_text_simple
torch.set_num_threads(1)
tok = tiktoken.get_encoding("gpt2")
cfg = {"vocab_size":50257,"context_length":256,"emb_dim":768,"n_heads":12,"n_layers":12,"drop_rate":0.1,"qkv_bias":False}
torch.manual_seed(123); model = GPTModel(cfg); model.eval()
print("== 4-6 generate_verbose")
def generate_verbose(model, idx, max_new_tokens, context_size, tokenizer, k=3):
    for step in range(max_new_tokens):
        with torch.no_grad(): logits = model(idx[:, -context_size:])[:, -1, :]
        probas = torch.softmax(logits, dim=-1)
        top_p, top_i = torch.topk(probas[0], k)
        print(f"[단계 {step+1}] " + " | ".join(f"{tokenizer.decode([i])!r}({p.item():.5f})" for p, i in zip(top_p, top_i)))
        idx = torch.cat((idx, torch.argmax(probas, dim=-1, keepdim=True)), dim=1)
    return idx
generate_verbose(model, torch.tensor([tok.encode("Hello, I am")]), 3, 256, tok)
print("== 5-6 sentence_ppl")
def sentence_ppl(m, t):
    ids = torch.tensor(tok.encode(t)).unsqueeze(0)
    with torch.no_grad(): logits = m(ids[:, :-1])
    loss = F.cross_entropy(logits.flatten(0, 1), ids[:, 1:].flatten())
    return loss.exp().item()
print(sentence_ppl(model, "I HAD always thought Jack Gisburn rather a cheap genius"))
print("== 5-3 조기 종료 스케치 문법 확인 생략 / 5-5 8-gram")
gen = tok.encode("I HAD always thought Jack Gisburn rather a cheap genius--though a good fellow")
src = tok.encode(open("the-verdict.txt", encoding="utf-8").read())
grams = {tuple(src[i:i+8]) for i in range(len(src)-7)}
g = [tuple(gen[i:i+8]) for i in range(len(gen)-7)]
print("암기율", sum(x in grams for x in g)/len(g), "고유 토큰 비율", len(set(gen))/len(gen))
print("== D-1 LambdaLR 비교")
def lr_at(step, total, warmup, initial, peak, min_lr):
    if step < warmup: return initial + step * (peak - initial) / warmup
    progress = (step - warmup) / (total - warmup)
    return min_lr + (peak - min_lr) * 0.5 * (1 + math.cos(math.pi * progress))
total, warm, ini, peak, mn = 135, 27, 1e-4, 1e-2, 1e-5
p = torch.nn.Parameter(torch.zeros(1)); opt = torch.optim.AdamW([p], lr=peak)
sch = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda s: lr_at(s, total, warm, ini, peak, mn) / peak)
a = []
for s in range(total):
    a.append(opt.param_groups[0]["lr"]); opt.step(); sch.step()
b = [lr_at(s, total, warm, ini, peak, mn) for s in range(total)]
print(np.allclose(a, b))
print("== E-1 LoRA 병합")
class LoRALayer(nn.Module):
    def __init__(self, in_dim, out_dim, rank, alpha):
        super().__init__(); self.A = nn.Parameter(torch.empty(in_dim, rank)); nn.init.kaiming_uniform_(self.A, a=math.sqrt(5)); self.B = nn.Parameter(torch.zeros(rank, out_dim)); self.alpha = alpha
    def forward(self, x): return self.alpha * (x @ self.A @ self.B)
class LinearWithLoRA(nn.Module):
    def __init__(self, linear, rank, alpha):
        super().__init__(); self.linear = linear; self.lora = LoRALayer(linear.in_features, linear.out_features, rank, alpha)
    def forward(self, x): return self.linear(x) + self.lora(x)
    def merge(self):
        with torch.no_grad(): self.linear.weight += (self.lora.alpha * self.lora.A @ self.lora.B).T
        return self.linear
def replace_linear_with_lora(model, rank, alpha):
    for name, module in model.named_children():
        if isinstance(module, nn.Linear): setattr(model, name, LinearWithLoRA(module, rank, alpha))
        else: replace_linear_with_lora(module, rank, alpha)
def replace_lora_with_merged_linear(model):
    for name, module in model.named_children():
        if isinstance(module, LinearWithLoRA): setattr(model, name, module.merge())
        else: replace_lora_with_merged_linear(module)
small = {"vocab_size":50257,"context_length":64,"emb_dim":64,"n_heads":4,"n_layers":2,"drop_rate":0.0,"qkv_bias":True}
torch.manual_seed(0); m = GPTModel(small); m.out_head = nn.Linear(64, 2); m.eval()
for q in m.parameters(): q.requires_grad = False
replace_linear_with_lora(m, 4, 4)
with torch.no_grad():
    for mod in m.modules():
        if isinstance(mod, LoRALayer): mod.B.normal_(0, 0.1)   # 학습된 상태 흉내
x = torch.randint(0, 50257, (2, 10)); y1 = m(x)
lora_only = {k: v for k, v in m.state_dict().items() if "lora" in k}
replace_lora_with_merged_linear(m); y2 = m(x)
print(torch.allclose(y1, y2, atol=1e-5), len(lora_only))
print("== E 파라미터 수 (124M, r=16)")
cfg2 = {"vocab_size":50257,"context_length":1024,"emb_dim":768,"n_heads":12,"n_layers":12,"drop_rate":0.0,"qkv_bias":True}
mm = GPTModel(cfg2); mm.out_head = nn.Linear(768, 2)
print("before", sum(p.numel() for p in mm.parameters() if p.requires_grad))
for q in mm.parameters(): q.requires_grad = False
replace_linear_with_lora(mm, 16, 16); print("lora", sum(p.numel() for p in mm.parameters() if p.requires_grad))
print("6장 방식", 7085568 + 1536 + 1538)

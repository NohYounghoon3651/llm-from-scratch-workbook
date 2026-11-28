import math, torch, tiktoken, torch.nn as nn, torch.nn.functional as F
from previous_chapters import GPTDatasetV1, create_dataloader_v1, MultiHeadAttention, GPTModel, LayerNorm, GELU, FeedForward
torch.set_num_threads(1)
raw = open("the-verdict.txt", encoding="utf-8").read()
tok = tiktoken.get_encoding("gpt2")
print("== 2-3 stride/batch 실험")
for L, S, B in [(4,1,8),(4,4,8),(256,128,4),(256,256,2)]:
    for dl in (True, False):
        d = create_dataloader_v1(raw, batch_size=B, max_length=L, stride=S, shuffle=False, drop_last=dl)
        print(L,S,B,"drop_last",dl,"samples",len(d.dataset),"batches",len(d))
print("== 2-5 임베딩 = 원핫 x 행렬")
torch.manual_seed(123); emb = nn.Embedding(6,3); lin = nn.Linear(6,3,bias=False); lin.weight = nn.Parameter(emb.weight.T.detach())
ids = torch.tensor([2,3,5,1]); print(torch.allclose(emb(ids), lin(F.one_hot(ids,6).float())))
print("== 2-6 파라미터 수", 50257*64 + 16*64)
print("== 3-1 starts 쿼리")
inputs = torch.tensor([[0.43,0.15,0.89],[0.55,0.87,0.66],[0.57,0.85,0.64],[0.22,0.58,0.33],[0.77,0.25,0.10],[0.05,0.80,0.55]])
w = torch.softmax(inputs @ inputs[2], dim=0); print(inputs @ inputs[2], w, w @ inputs)
print("== 3-2 스케일링")
torch.manual_seed(0)
for dk in [2,16,64,256,1024]:
    q,k = torch.randn(6,dk), torch.randn(6,dk); s = q@k.T
    print(dk, round(s.std().item(),2), round(torch.softmax(s,-1).max(-1).values.mean().item(),3), round(torch.softmax(s/dk**0.5,-1).max(-1).values.mean().item(),3))
print("== 3-3 코잘 마스크 검증")
from previous_chapters import MultiHeadAttention as MHA
class CausalAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout, qkv_bias=False):
        super().__init__(); self.W_query=nn.Linear(d_in,d_out,bias=qkv_bias); self.W_key=nn.Linear(d_in,d_out,bias=qkv_bias); self.W_value=nn.Linear(d_in,d_out,bias=qkv_bias)
        self.dropout=nn.Dropout(dropout); self.register_buffer('mask', torch.triu(torch.ones(context_length,context_length),diagonal=1))
    def forward(self,x):
        b,n,_=x.shape; k=self.W_key(x); q=self.W_query(x); v=self.W_value(x); s=q@k.transpose(1,2); s.masked_fill_(self.mask.bool()[:n,:n],-torch.inf)
        return self.dropout(torch.softmax(s/k.shape[-1]**0.5,-1))@v
torch.manual_seed(123); ca = CausalAttention(3,2,6,0.0); ca.eval()
batch = torch.stack((inputs,inputs)); o1 = ca(batch); x2 = batch.clone(); x2[:,5] = torch.rand(3); o2 = ca(x2)
print(torch.allclose(o1[:,:5],o2[:,:5]), torch.allclose(o1[:,5],o2[:,5]))
print("== 3-5 MHA 파라미터")
mha = MultiHeadAttention(768,768,1024,0.0,num_heads=12); print(sum(p.numel() for p in mha.parameters()))
print("== 4-1 LayerNorm vs nn.LayerNorm")
x = torch.randn(4,10,768); ln = LayerNorm(768); tl = nn.LayerNorm(768, eps=1e-5); print(torch.allclose(ln(x), tl(x), atol=1e-5), [n for n,_ in tl.named_parameters()])
print("== 4-2 GELU 도함수")
g = GELU(); xx = torch.tensor([-1.,0.,1.], requires_grad=True); g(xx).sum().backward(); print(xx.grad)
xs = torch.linspace(-3,3,200); print((g(xs)-F.gelu(xs, approximate='tanh')).abs().max())
print("== 4-5 파라미터 지도")
cfg = {"vocab_size":50257,"context_length":1024,"emb_dim":768,"n_heads":12,"n_layers":12,"drop_rate":0.1,"qkv_bias":False}
m = GPTModel(cfg)
for n,c in m.named_children(): print(n, sum(p.numel() for p in c.parameters()))
for n,c in m.trf_blocks[0].named_children(): print(" blk0", n, sum(p.numel() for p in c.parameters()))
print("== A-2 자동미분 손계산")
a = torch.sigmoid(torch.tensor(1.1*2.2)); print(a.item(), (a-1).item(), ((a-1)*1.1).item())

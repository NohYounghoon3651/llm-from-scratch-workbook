# 부록 A 파이토치 소개 — 슬라이드 코드 실행 스크립트 (tools/docs/gen.js 로 생성, 직접 수정 금지)
# 슬라이드와 같은 순서로 실행합니다. 장 폴더의 실습 준비 슬라이드대로 파일을 복사한 작업 폴더에서 실행하세요.
# 빈칸 채우기 슬라이드는 주석으로만 넣었습니다 (workbook/appA-워크시트.md 참고).

# %% A.2.1 스칼라, 벡터, 행렬, 텐서
import torch
import numpy as np

tensor0d = torch.tensor(1)                 # 0D 스칼라
tensor1d = torch.tensor([1, 2, 3])         # 1D 벡터
tensor2d = torch.tensor([[1, 2],
                         [3, 4]])          # 2D 행렬
tensor3d_1 = torch.tensor([[[1, 2], [3, 4]],
                           [[5, 6], [7, 8]]])  # 3D

ary3d = np.array([[[1, 2], [3, 4]],
                  [[5, 6], [7, 8]]])
tensor3d_2 = torch.tensor(ary3d)      # 복사
tensor3d_3 = torch.from_numpy(ary3d)  # 메모리 공유

ary3d[0, 0, 0] = 999
print(tensor3d_2)   # 그대로
print(tensor3d_3)   # 바뀜!

# %% A.2.2~A.2.3 자료형과 주요 연산
tensor1d = torch.tensor([1, 2, 3])
print(tensor1d.dtype)                  # 정수 → int64
floatvec = torch.tensor([1.0, 2.0, 3.0])
print(floatvec.dtype)                  # 실수 → float32
floatvec = tensor1d.to(torch.float32)  # 변환

tensor2d = torch.tensor([[1, 2, 3],
                         [4, 5, 6]])
print(tensor2d.shape)
print(tensor2d.reshape(3, 2))
print(tensor2d.view(3, 2))
print(tensor2d.T)
print(tensor2d.matmul(tensor2d.T))
print(tensor2d @ tensor2d.T)

# %% A.3 계산 그래프로 보는 로지스틱 회귀
import torch.nn.functional as F

y = torch.tensor([1.0])   # 정답 레이블
x1 = torch.tensor([1.1])  # 입력 특성
w1 = torch.tensor([2.2])  # 가중치
b = torch.tensor([0.0])   # 편향

z = x1 * w1 + b           # 선형 결합
a = torch.sigmoid(z)      # 활성화 & 출력

loss = F.binary_cross_entropy(a, y)
print(loss)

# %% A.4 자동 미분: grad와 backward
from torch.autograd import grad

w1 = torch.tensor([2.2], requires_grad=True)
b = torch.tensor([0.0], requires_grad=True)

z = x1 * w1 + b
a = torch.sigmoid(z)
loss = F.binary_cross_entropy(a, y)

# 방법 1: grad 함수로 직접 계산
grad_L_w1 = grad(loss, w1, retain_graph=True)
grad_L_b = grad(loss, b, retain_graph=True)
print(grad_L_w1)
print(grad_L_b)

# 방법 2: backward (실전에서 사용)
loss.backward()
print(w1.grad)
print(b.grad)

# %% A.5 nn.Module로 다층 신경망 만들기
class NeuralNetwork(torch.nn.Module):
    def __init__(self, num_inputs, num_outputs):
        super().__init__()
        self.layers = torch.nn.Sequential(
            # 1st hidden layer
            torch.nn.Linear(num_inputs, 30),
            torch.nn.ReLU(),
            # 2nd hidden layer
            torch.nn.Linear(30, 20),
            torch.nn.ReLU(),
            # output layer
            torch.nn.Linear(20, num_outputs),
        )

    def forward(self, x):
        logits = self.layers(x)
        return logits

model = NeuralNetwork(50, 3)
print(model)
num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print("Total number of trainable model parameters:", num_params)   # 2213
print(model.layers[0].weight.shape)                                 # torch.Size([30, 50])

# %% A.5 초기화, 순전파, 추론 모드
torch.manual_seed(123)
model = NeuralNetwork(50, 3)
print(model.layers[0].weight)

torch.manual_seed(123)
X = torch.rand((1, 50))
out = model(X)
print(out)

with torch.no_grad():
    out = model(X)
print(out)

with torch.no_grad():
    out = torch.softmax(model(X), dim=1)
print(out)

# %% A.6 Dataset과 DataLoader
X_train = torch.tensor([[-1.2, 3.1], [-0.9, 2.9], [-0.5, 2.6],
                        [2.3, -1.1], [2.7, -1.5]])
y_train = torch.tensor([0, 0, 0, 1, 1])
X_test = torch.tensor([[-0.8, 2.8], [2.6, -1.6]])
y_test = torch.tensor([0, 1])

from torch.utils.data import Dataset, DataLoader

class ToyDataset(Dataset):
    def __init__(self, X, y):
        self.features = X
        self.labels = y
    def __getitem__(self, index):
        one_x = self.features[index]
        one_y = self.labels[index]
        return one_x, one_y
    def __len__(self):
        return self.labels.shape[0]

train_ds = ToyDataset(X_train, y_train)
test_ds = ToyDataset(X_test, y_test)

torch.manual_seed(123)
train_loader = DataLoader(dataset=train_ds, batch_size=2, shuffle=True,
                          num_workers=0, drop_last=True)
test_loader = DataLoader(dataset=test_ds, batch_size=2, shuffle=False, num_workers=0)

for idx, (x, y) in enumerate(train_loader):
    print(f"Batch {idx+1}:", x, y)

# %% A.7 전형적인 훈련 루프
import torch.nn.functional as F
torch.manual_seed(123)
model = NeuralNetwork(num_inputs=2, num_outputs=2)
optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
num_epochs = 3

for epoch in range(num_epochs):
    model.train()
    for batch_idx, (features, labels) in enumerate(train_loader):
        logits = model(features)
        loss = F.cross_entropy(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        print(f"Epoch: {epoch+1:03d}/{num_epochs:03d}"
              f" | Batch {batch_idx:03d}/{len(train_loader):03d}"
              f" | Train/Val Loss: {loss:.2f}")
    model.eval()

# %% A.7~A.8 정확도 계산과 저장·로드
model.eval()
with torch.no_grad():
    outputs = model(X_train)
torch.set_printoptions(sci_mode=False)
probas = torch.softmax(outputs, dim=1)
predictions = torch.argmax(probas, dim=1)        # tensor([0, 0, 0, 1, 1])

def compute_accuracy(model, dataloader):
    model = model.eval()
    correct = 0.0
    total_examples = 0
    for idx, (features, labels) in enumerate(dataloader):
        with torch.no_grad():
            logits = model(features)
        predictions = torch.argmax(logits, dim=1)
        compare = labels == predictions
        correct += torch.sum(compare)
        total_examples += len(compare)
    return (correct / total_examples).item()

print(compute_accuracy(model, train_loader))    # 1.0
print(compute_accuracy(model, test_loader))     # 1.0

torch.save(model.state_dict(), "model.pth")
model = NeuralNetwork(2, 2)   # 원래 모델과 구조가 정확히 같아야 함
model.load_state_dict(torch.load("model.pth", weights_only=True))

# %% 훈련 루프 버그
for x, y in train_loader:
    logits = model(x)
    loss = F.cross_entropy(logits, y)
    loss.backward()
    optimizer.step()

# %% A.9.1~A.9.2 GPU 연산과 단일 GPU 훈련
print(torch.cuda.is_available())

if torch.cuda.is_available():        # GPU가 없는 PC에서는 이 블록을 건너뜀
    tensor_1 = torch.tensor([1., 2., 3.]).to("cuda")
    tensor_2 = torch.tensor([4., 5., 6.]).to("cuda")
    print(tensor_1 + tensor_2)      # tensor([5., 7., 9.], device='cuda:0')
    tensor_1 = tensor_1.to("cpu")
    # print(tensor_1 + tensor_2)    # RuntimeError: 서로 다른 장치

# 단일 GPU 훈련: 3줄만 추가
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")   # NEW
model = NeuralNetwork(num_inputs=2, num_outputs=2)
model = model.to(device)                                                # NEW
optimizer = torch.optim.SGD(model.parameters(), lr=0.5)

for epoch in range(num_epochs):
    model.train()
    for batch_idx, (features, labels) in enumerate(train_loader):
        features, labels = features.to(device), labels.to(device)       # NEW
        logits = model(features)
        loss = F.cross_entropy(logits, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

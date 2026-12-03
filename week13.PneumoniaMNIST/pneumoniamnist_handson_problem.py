# 각 TODO 주석 아래의 빈칸 코드(... 또는 raise)를 교체한 뒤 위에서부터 실행하세요.
# %% 1. 데이터 불러오기
import os
from pathlib import Path

# Windows에서 NumPy와 PyTorch가 서로 다른 OpenMP DLL을 중복 로드하지 않도록 합니다.
# 그래도 OMP Error #15가 나면 콘솔(커널)을 재시작한 뒤 이 셀부터 다시 실행하세요.
if os.name == "nt":
    os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import numpy as np
import torch
import matplotlib.pyplot as plt
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

EPOCHS = 10
BATCH_SIZE = 64  # 32, 64, 128 등으로 바꾸고 첫 셀부터 다시 실행하세요.
LEARNING_RATE = 0.05
SEED = 42
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
data_path = Path(__file__).resolve().parent / "pneumoniamnist" / "pneumoniamnist.npz"

if not data_path.is_file():  # pneumoniamnist 폴더가 없으면 코드와 같은 폴더의 NPZ를 씁니다.
    data_path = Path(__file__).with_name("pneumoniamnist.npz")

datasets = {}
with np.load(data_path) as data:
    for split in ("train", "val", "test"):
        raw_images = data[f"{split}_images"]  # NumPy 배열, 크기 (N, 28, 28), 자료형 uint8
        raw_labels = data[f"{split}_labels"]  # NumPy 배열, 크기 (N, 1), 자료형 uint8
        # 설명  raw_images를 (N, 1, 28, 28) 실수 텐서로 만들고 픽셀을 0~1로 변환하세요.
        # 힌트  torch.from_numpy로 텐서를 만든 뒤 실수형으로 바꾸고, 채널 축을 인덱스 1에 추가하세요.
        #       uint8 픽셀의 최댓값은 255입니다.
        # TODO 1
        images = torch.from_numpy(raw_images).float().unsqueeze(1) / 255.0
        # 설명  raw_labels를 CrossEntropyLoss에 전달할 수 있는 1차원 정수 텐서로 만드세요.
        # 힌트  PyTorch의 long 자료형을 사용하고 크기를 (N, 1)에서 (N,)으로 바꾸세요.
        # TODO 2
        labels = torch.from_numpy(raw_labels).long().squeeze(1)
        # 자가 점검  여기서 멈추면 메시지에 적힌 TODO를 다시 확인하세요.
        assert images.shape == (len(raw_images), 1, 28, 28) and images.dtype == torch.float32, \
            "TODO 1: images는 크기 (N, 1, 28, 28), 자료형 float32여야 합니다."
        assert images.min() >= 0 and images.max() <= 1, "TODO 1: 픽셀을 0~1로 바꿨나요?"
        assert labels.shape == (len(raw_labels),) and labels.dtype == torch.long, \
            "TODO 2: labels는 크기 (N,), 자료형 long이어야 합니다."
        datasets[split] = TensorDataset(images, labels)
        print(f"{split}: {len(labels)} images")

val_loader = DataLoader(datasets["val"], batch_size=BATCH_SIZE)
test_loader = DataLoader(datasets["test"], batch_size=BATCH_SIZE)
print(f"Device: {device} | SGD | lr={LEARNING_RATE} | batch={BATCH_SIZE}")


@torch.no_grad()
def confusion_matrix(model, loader):
    model.eval()
    counts = torch.zeros(4, dtype=torch.long)
    for images, labels in loader:
        scores = model(images.to(device)).cpu()  # 영상마다 [정상 점수, 폐렴 점수], 크기 (B, 2)
        # 설명  영상마다 점수가 가장 높은 클래스를 예측 라벨로 고르세요. 결과 크기는 (B,)입니다.
        # 힌트  클래스 축은 dim=1입니다. 최댓값 자체가 아니라 최댓값이 있는 위치(인덱스)가 필요합니다.
        # TODO 3
        predictions = scores.argmax(dim=1)
        assert predictions.shape == labels.shape, "TODO 3: predictions는 크기 (B,)여야 합니다."
        counts += torch.bincount(2 * labels + predictions, minlength=4)
    # 행은 실제 라벨, 열은 예측 라벨. 0은 정상, 1은 폐렴.
    return counts.reshape(2, 2)


def train(model, name):
    model.to(device)
    train_loader = DataLoader(
        datasets["train"], batch_size=BATCH_SIZE, shuffle=True,
        generator=torch.Generator().manual_seed(SEED),
    )
    print(f"{name}: {len(train_loader)} mini-batches per epoch")
    optimizer = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.CrossEntropyLoss()
    loss_history = []

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for images, labels in train_loader:
            # 설명  모델이 출력한 점수와 정답 라벨로 배치 손실을 계산하세요.
            # 힌트  영상과 라벨을 모두 device로 옮기세요. loss_fn에는 모델 출력, 정답 라벨 순서로 넣습니다.
            # TODO 4
            loss = loss_fn(model(images.to(device)), labels.to(device))
            total_loss += loss.item() * len(labels)
            # 설명  이전 배치의 기울기를 지우고, 이번 배치 손실의 기울기를 계산한 다음 가중치를 갱신하세요.
            # 힌트  optimizer의 기울기 초기화 → loss의 역전파 → optimizer 한 단계 진행 순서로 세 줄을 작성하세요.
            
            # TODO 5
            optimizer.zero_grad() # 기울기 초기화
            loss.backward() # 이번 배치 loss의 기울기 계산
            optimizer.step() # 모델 가중치 한 번 갱신

        # 마지막 배치까지 영상 수를 반영한 epoch 평균입니다.
        loss_history.append(total_loss / len(train_loader.dataset))
        matrix = confusion_matrix(model, val_loader)
        val_accuracy = matrix.trace() / matrix.sum()
        print(f"{name} | Epoch {epoch:2d}/{EPOCHS} | Val accuracy {val_accuracy:.2%}")
    return loss_history


# %% 2. FCNN 학습
torch.manual_seed(SEED)
fcnn = nn.Sequential(
    # 설명  영상의 배치 축을 유지하면서 픽셀을 펼친 다음 은닉층 값 64개를 만드세요.
    # 힌트  Sequential 안에 Flatten과 Linear를 순서대로 넣으세요. 영상 한 장의 픽셀 수는 28 × 28입니다.
    # TODO 6
    nn.Flatten(),
    nn.Linear(28 * 28, 64),
    nn.ReLU(),
    nn.Linear(64, 2),
)
fcnn_losses = train(fcnn, "FCNN")

# %% 3. CNN 학습 (LeNet 스타일)
torch.manual_seed(SEED)
cnn = nn.Sequential(
    # 설명  첫 번째 합성곱 블록을 작성하세요. 출력은 (B, 6, 14, 14)입니다.
    # 힌트  5×5 합성곱에 패딩 2를 주고 Tanh를 적용한 뒤, 2×2 평균 풀링으로 높이와 너비를 절반으로 줄이세요.
    # TODO 7
    nn.Conv2d(1, 6, kernel_size=5, padding=2),
    nn.Tanh(),
    nn.AvgPool2d(2),
    nn.Conv2d(6, 16, kernel_size=5),
    nn.Tanh(),
    nn.AvgPool2d(2),
    nn.Flatten(),
    # 설명  펼친 특징을 첫 완전연결층의 은닉값 120개로 변환하세요.
    # 힌트  (6, 14, 14)에서 시작해 5×5 합성곱(패딩 없음)과 2×2 평균 풀링을 지난 뒤의 채널 × 높이 × 너비를 계산하세요.
    #       패딩 없이 한 칸씩 움직이면 한 변은 (입력 − 커널 + 1)이 되고, 2×2 풀링은 한 변을 절반으로 줄입니다.
    # TODO 8
    nn.Linear(16 * 5 * 5, 120),
    nn.Tanh(),
    nn.Linear(120, 84),
    nn.Tanh(),
    nn.Linear(84, 2),
)
cnn_losses = train(cnn, "CNN")

# %% 4. 테스트 결과 비교
print("\nModel    Accuracy   Sensitivity   Specificity   Balanced acc.")
for name, model in (("FCNN", fcnn), ("CNN", cnn)):
    matrix = confusion_matrix(model, test_loader)
    assert matrix.sum().item() == len(datasets["test"])
    tn, fp, fn, tp = matrix.flatten().tolist()
    accuracy = (tp + tn) / (tn + fp + fn + tp)
    # 설명  폐렴 민감도, 정상 특이도, 두 클래스를 같은 비중으로 합친 균형 정확도를 계산하세요.
    # 힌트  민감도의 분모는 실제 폐렴 영상 수, 특이도의 분모는 실제 정상 영상 수입니다.
    #       균형 정확도는 민감도와 특이도의 평균입니다.
    # TODO 9
    sensitivity = tp / (tp + fn)
    specificity = tn / (tn + fp)
    balanced_accuracy = (sensitivity + specificity) / 2
    print(f"{name:<7} {accuracy:>9.2%} {sensitivity:>13.2%} "
          f"{specificity:>13.2%} {balanced_accuracy:>15.2%}")

# 질문 1  FCNN과 CNN의 테스트 정확도 차이는 민감도와 특이도 중 어느 쪽에서 주로 생겼나요?
#         균형 정확도로 비교해도 두 모델의 순위가 같나요?
# 질문 2  모든 테스트 영상을 폐렴으로 예측하는 모델의 정확도와 균형 정확도는 각각 얼마인가요?
#         (테스트 세트: 정상 234장, 폐렴 390장) 이 결과로 볼 때 균형 정확도를 함께 보는 이유는 무엇인가요?

# %% 5. 제공 코드 — epoch별 학습 loss 비교
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharex=True, sharey=True,
                         constrained_layout=True)
epochs = range(1, EPOCHS + 1)
for ax, name, losses in zip(axes, ("FCNN", "CNN"), (fcnn_losses, cnn_losses)):
    ax.plot(epochs, losses, marker="o")
    ax.set(title=name, xlabel="Epoch", xticks=epochs)
    ax.grid(alpha=0.25)
axes[0].set_ylabel("Mean training loss")
fig.suptitle(f"Training loss by epoch | SGD, batch={BATCH_SIZE}")
plt.show()

# 질문 3  손실이 가장 빠르게 줄어드는 구간은 어디인가요? CNN의 처음 몇 epoch 동안 나온 검증 정확도 74.24%는
#         검증 세트의 폐렴 비율(389/524)과 같습니다. 이 값은 무엇을 뜻하나요?
#         BATCH_SIZE를 32와 128로 바꾸면 epoch당 미니배치 수와 이 구간의 길이가 어떻게 달라지나요?

# %% 6. 제공 코드 — 같은 테스트 영상의 실제 라벨과 두 모델의 예측 비교
test_images, test_labels = datasets["test"].tensors
rng = np.random.default_rng(SEED)
# 위 행은 실제 정상, 아래 행은 실제 폐렴입니다. 각 클래스에서 4장씩 뽑습니다.
indices = np.concatenate([
    rng.choice(np.flatnonzero(test_labels.numpy() == label), size=4, replace=False)
    for label in (0, 1)
])
sample_images = test_images[indices].to(device)
fcnn.eval()
cnn.eval()
with torch.no_grad():
    fcnn_pred = fcnn(sample_images).argmax(dim=1).tolist()
    cnn_pred = cnn(sample_images).argmax(dim=1).tolist()

names = ("Normal", "Pneumonia")
fig, axes = plt.subplots(2, 4, figsize=(10, 6.5), constrained_layout=True)
for ax, idx, pred_f, pred_c in zip(axes.flat, indices, fcnn_pred, cnn_pred):
    true_label = test_labels[idx].item()
    ax.imshow(test_images[idx, 0], cmap="gray", vmin=0, vmax=1)
    ax.set_title(f"Test #{idx} | True: {names[true_label]}\n"
                 f"FCNN: {names[pred_f]} | CNN: {names[pred_c]}", fontsize=9)
    ax.axis("off")
fig.suptitle(f"Test samples: true and predicted labels | SGD, batch={BATCH_SIZE}")
plt.show()

# 질문 4  8장 중 실제 라벨과 다른 예측이 있나요? 있다면 어느 모델의 예측인가요?
#         이 8장에서 본 결과와 4번 셀에서 테스트 세트 전체로 계산한 지표는 무엇이 다른가요?

# %%

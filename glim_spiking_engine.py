#!/usr/bin/env python3
"""
GLIM Spiking Neural Engine v0.2
한글 비트 → 스파이크 열차 → snnTorch + GPU 학습
"""

import torch
import torch.nn as nn
import snntorch as snn
import numpy as np
import time
import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glim_encoder import (CONSONANT_BITS, VOWEL_BITS,
                          CHOSUNG_LIST, JUNGSUNG_LIST,
                          decompose_syllable, get_consonant_bits,
                          COMPOUND_JONG_BITS)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.manual_seed(42)
np.random.seed(42)

CH_X, CH_Y, CH_O = 0, 1, 2
CH_CHO, CH_JUNG, CH_JONG = 3, 4, 5
N_CHANNELS = 6


# ── GLIM 비트 → 스파이크 변환 (기존 로직 유지) ──

def glim_bits_to_elements(bits_str):
    elements = []
    i = 0
    while i < len(bits_str):
        if bits_str[i] == '0':
            elements.append('0')
            i += 1
        elif i + 1 < len(bits_str):
            pair = bits_str[i:i+2]
            elements.append('1x' if pair == '10' else '1y')
            i += 2
        else:
            i += 1
    return elements


def syllable_to_spike_train(char):
    result = decompose_syllable(char)
    if not result:
        return None
    cho, jung, jong = result
    spikes = []

    cho_bits = get_consonant_bits(cho)
    for elem in glim_bits_to_elements(cho_bits):
        spike = np.zeros(N_CHANNELS)
        spike[CH_CHO] = 1.0
        if elem == '1x': spike[CH_X] = 1.0
        elif elem == '1y': spike[CH_Y] = 1.0
        elif elem == '0': spike[CH_O] = 1.0
        spikes.append(spike)

    jung_bits = VOWEL_BITS[jung]
    for elem in glim_bits_to_elements(jung_bits):
        spike = np.zeros(N_CHANNELS)
        spike[CH_JUNG] = 1.0
        if elem == '1x': spike[CH_X] = 1.0
        elif elem == '1y': spike[CH_Y] = 1.0
        elif elem == '0': spike[CH_O] = 1.0
        spikes.append(spike)

    if jong:
        jong_bits = get_consonant_bits(jong)
        for elem in glim_bits_to_elements(jong_bits):
            spike = np.zeros(N_CHANNELS)
            spike[CH_JONG] = 1.0
            if elem == '1x': spike[CH_X] = 1.0
            elif elem == '1y': spike[CH_Y] = 1.0
            elif elem == '0': spike[CH_O] = 1.0
            spikes.append(spike)

    return np.array(spikes)


def pad_spike_trains(trains, max_len=None):
    """가변 길이 spike train을 패딩해서 배치 텐서로"""
    if max_len is None:
        max_len = max(t.shape[0] for t in trains)
    batch = np.zeros((len(trains), max_len, N_CHANNELS))
    lengths = []
    for i, t in enumerate(trains):
        L = min(t.shape[0], max_len)
        batch[i, :L] = t[:L]
        lengths.append(L)
    return batch, lengths


# ── snnTorch 기반 SNN 모델 ──

class GLIMSpikingNet(nn.Module):
    def __init__(self, n_classes, hidden1=64, hidden2=128, beta1=0.8, beta2=0.7):
        super().__init__()
        self.fc1 = nn.Linear(N_CHANNELS, hidden1)
        self.lif1 = snn.Leaky(beta=beta1)
        self.fc2 = nn.Linear(hidden1, hidden2)
        self.lif2 = snn.Leaky(beta=beta2)
        self.fc_out = nn.Linear(hidden2, n_classes)

    def forward(self, x):
        """x: (batch, timesteps, channels)"""
        T = x.size(1)
        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()
        spk2_rec = []

        for t in range(T):
            cur1 = self.fc1(x[:, t, :])
            spk1, mem1 = self.lif1(cur1, mem1)
            cur2 = self.fc2(spk1)
            spk2, mem2 = self.lif2(cur2, mem2)
            spk2_rec.append(spk2)

        # spike rate coding: 평균 발화율로 분류
        spk2_rec = torch.stack(spk2_rec, dim=0)  # (T, batch, hidden2)
        rate = spk2_rec.mean(dim=0)  # (batch, hidden2)
        logits = self.fc_out(rate)
        return logits

    def get_rep(self, char):
        """단일 글자의 스파이크 표상 추출"""
        train = syllable_to_spike_train(char)
        if train is None:
            return np.zeros(128)
        x = torch.tensor(train, dtype=torch.float32).unsqueeze(0).to(DEVICE)
        T = x.size(1)
        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()
        spk2_rec = []
        with torch.no_grad():
            for t in range(T):
                cur1 = self.fc1(x[:, t, :])
                spk1, mem1 = self.lif1(cur1, mem1)
                cur2 = self.fc2(spk1)
                spk2, mem2 = self.lif2(cur2, mem2)
                spk2_rec.append(spk2)
        spk2_rec = torch.stack(spk2_rec, dim=0)
        rate = spk2_rec.mean(dim=0)
        return rate.squeeze(0).cpu().numpy()


def cosine_sim(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return np.dot(a, b) / (na * nb) if na > 0 and nb > 0 else 0.0


def run():
    print()
    print("  ╔════════════════════════════════════════════════╗")
    print("  ║  GLIM Spiking Neural Engine v0.2              ║")
    print("  ║  한글 비트 → 스파이크 → snnTorch + GPU        ║")
    print("  ║  고정벡터 없음 · BPE 없음 · 가변길이 그대로   ║")
    print("  ╚════════════════════════════════════════════════╝")
    print(f"  Device: {DEVICE}")

    # ── 1. 스파이크 시각화 ──
    print(f"\n{'═'*60}")
    print(f"  ■ 실험 1: 스파이크 열차 시각화")
    print(f"{'═'*60}")

    ch_names = ['ㅡ(1x)', 'ㅣ(1y)', 'ㅇ(0) ', '초성  ', '중성  ', '종성  ']
    for ch in ['가', '나', '한', '글']:
        train = syllable_to_spike_train(ch)
        T = train.shape[0]
        print(f"\n  [{ch}] {T} timesteps")
        print(f"         {''.join([f't{t:<3d}' for t in range(T)])}")
        for c in range(N_CHANNELS):
            row = f"  {ch_names[c]}  "
            for t in range(T):
                row += " ●  " if train[t, c] > 0 else " ·  "
            print(row)

    # ── 2. 연산량 비교 ──
    print(f"\n{'═'*60}")
    print(f"  ■ 실험 2: 연산량 — GLIM 스파이크 vs Transformer")
    print(f"{'═'*60}")
    print(f"\n  {'글자':^6} {'GLIM':^8} {'Trans':^8} {'절감':^8}")
    print(f"  {'─'*36}")
    for ch in ['아', '나', '가', '한', '글', '뿔']:
        train = syllable_to_spike_train(ch)
        if train is not None:
            T = train.shape[0]
            print(f"  {ch:^6} {T:^8} {12:^8} {(1-T/12)*100:>+6.1f}%")

    # ── 3. 초성 분류 학습 (snnTorch + GPU) ──
    print(f"\n{'═'*60}")
    print(f"  ■ 실험 3: 초성 분류 학습 (snnTorch + GPU)")
    print(f"{'═'*60}")

    label_names = CHOSUNG_LIST[:14]
    train_data_np, labels = [], []
    for ci, con in enumerate(label_names):
        for vow in ['ㅏ', 'ㅓ', 'ㅗ', 'ㅜ', 'ㅡ', 'ㅣ', 'ㅔ', 'ㅐ']:
            cho_idx = CHOSUNG_LIST.index(con)
            jung_idx = JUNGSUNG_LIST.index(vow)
            code = 0xAC00 + cho_idx * 21 * 28 + jung_idx * 28
            st = syllable_to_spike_train(chr(code))
            if st is not None:
                train_data_np.append(st)
                labels.append(ci)

    # 패딩 + 텐서 변환
    batch_np, lengths = pad_spike_trains(train_data_np)
    X = torch.tensor(batch_np, dtype=torch.float32).to(DEVICE)
    Y = torch.tensor(labels, dtype=torch.long).to(DEVICE)

    print(f"  데이터: {len(labels)}개, 클래스: {len(label_names)}개")
    print(f"  최대 timestep: {X.size(1)}, 채널: {N_CHANNELS}")

    net = GLIMSpikingNet(n_classes=len(label_names)).to(DEVICE)
    optimizer = torch.optim.Adam(net.parameters(), lr=0.005)
    criterion = nn.CrossEntropyLoss()

    total_params = sum(p.numel() for p in net.parameters())
    print(f"  params: {total_params:,}")

    t0 = time.time()
    for epoch in range(200):
        net.train()
        # 미니배치 없이 전체 한방 (데이터 작으니까)
        logits = net(X)
        loss = criterion(logits, Y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        pred = logits.argmax(dim=1)
        acc = (pred == Y).float().mean().item() * 100

        if (epoch+1) % 20 == 0:
            print(f"  Epoch {epoch+1:3d}/200  Loss: {loss.item():.4f}  Acc: {acc:.1f}%")

        if acc >= 99.9:
            print(f"  Epoch {epoch+1:3d}/200  Loss: {loss.item():.4f}  Acc: {acc:.1f}% [수렴]")
            break

    elapsed = time.time() - t0
    print(f"  학습 시간: {elapsed:.1f}s")

    # ── 4. 가획 검증 ──
    print(f"\n{'═'*60}")
    print(f"  ■ 실험 4: 가획 관계 표상 유사도")
    print(f"{'═'*60}")

    net.eval()
    pairs_g = [('가','카','ㄱ→ㅋ'),('나','다','ㄴ→ㄷ'),('다','타','ㄷ→ㅌ'),('사','자','ㅅ→ㅈ')]
    pairs_u = [('가','마','무관'),('나','하','무관'),('사','파','무관'),('다','바','무관')]

    print(f"\n  가획 쌍:")
    gs = []
    for c1, c2, d in pairs_g:
        s = cosine_sim(net.get_rep(c1), net.get_rep(c2))
        gs.append(s)
        bar = "█"*int(max(0,s)*30) + "░"*(30-int(max(0,s)*30))
        print(f"  {c1}-{c2} ({d:6s}): {s:.4f} |{bar}|")

    print(f"\n  비관련 쌍:")
    us = []
    for c1, c2, d in pairs_u:
        s = cosine_sim(net.get_rep(c1), net.get_rep(c2))
        us.append(s)
        bar = "█"*int(max(0,s)*30) + "░"*(30-int(max(0,s)*30))
        print(f"  {c1}-{c2} ({d:6s}): {s:.4f} |{bar}|")

    ag, au = np.mean(gs), np.mean(us)
    print(f"\n  가획 평균: {ag:.4f} | 비관련 평균: {au:.4f} | 차이: {ag-au:+.4f}")
    print(f"  -> {'가획 관계가 표상에 반영됨' if ag > au else '학습 더 필요'}")

    # ── 5. 모음조화 ──
    print(f"\n{'═'*60}")
    print(f"  ■ 실험 5: 모음 조화 군집")
    print(f"{'═'*60}")

    yr = [net.get_rep(c) for c in ['고','가','오','아']]
    er = [net.get_rep(c) for c in ['구','거','우','어']]

    yi = [cosine_sim(yr[i],yr[j]) for i in range(4) for j in range(i+1,4)]
    ei = [cosine_sim(er[i],er[j]) for i in range(4) for j in range(i+1,4)]
    cr = [cosine_sim(y,e) for y in yr for e in er]

    ay, ae, ac = np.mean(yi), np.mean(ei), np.mean(cr)
    intra = (ay+ae)/2
    print(f"\n  양성 내부: {ay:.4f} | 음성 내부: {ae:.4f} | 교차: {ac:.4f}")
    print(f"  -> {'모음조화 군집 형성' if intra > ac else '분리 미약'}")

    # ── 결론 ──
    print(f"\n{'═'*60}")
    print(f"  ■ 결론")
    print(f"{'═'*60}")
    print(f"""
  GLIM 비트 -> 스파이크 열차 -> snnTorch GPU 학습

  - 고정 길이 벡터 변환 없음
  - BPE 토크나이저 없음
  - 비트가 곧 입력, 스파이크가 곧 표상
  - 가변 길이를 패딩으로 배치 처리
  - snnTorch + CUDA GPU 가속
  - params: {total_params:,}
  - 학습 시간: {elapsed:.1f}s
""")
    print(f"{'═'*60}\n")


if __name__ == '__main__':
    run()

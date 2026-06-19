# Atari Breakout - Double DQN

Double DQN 알고리즘을 사용하여 Atari Breakout 게임을 학습하는 강화학습 프로젝트입니다.

## 알고리즘

- **Double DQN** (van Hasselt et al., 2016): online 네트워크로 행동을 선택하고, target 네트워크로 Q값을 평가하여 과대추정(overestimation) 편향을 줄입니다.
- **CNN 아키텍처**: DeepMind Nature (Mnih et al., 2015) 구조 사용
- **경험 리플레이**: 100K 크기의 원형 버퍼
- **ε-greedy 탐색**: 선형 감소 (1.0 → 0.01)

## 설치

```bash
pip install -r requirements.txt
```

## 사용법

### 학습
```bash
python train.py
```

### 학습 재개
```bash
python train.py --resume runs/checkpoint_500000.pt
```

### 평가
```bash
python evaluate.py --checkpoint runs/checkpoint_final.pt --episodes 10
```

### 영상 녹화
```bash
python evaluate.py --checkpoint runs/checkpoint_final.pt --record
```

### TensorBoard
```bash
tensorboard --logdir runs
```

## 프로젝트 구조

| 파일 | 설명 |
|---|---|
| `config.py` | 하이퍼파라미터 |
| `model.py` | DQN CNN 아키텍처 |
| `replay_buffer.py` | 경험 리플레이 버퍼 |
| `wrappers.py` | Atari 환경 전처리 래퍼 |
| `agent.py` | Double DQN 에이전트 |
| `train.py` | 학습 루프 |
| `evaluate.py` | 평가 및 영상 녹화 |
# DQN

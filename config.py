import torch

# 환경
ENV_NAME = "ALE/Breakout-v5"
FRAME_STACK = 4
FRAME_SKIP = 4
IMG_SIZE = (84, 84)

# 학습
GAMMA = 0.99
LR = 1e-4
BATCH_SIZE = 32
REPLAY_SIZE = 100_000
MIN_REPLAY = 10_000
TARGET_UPDATE_FREQ = 10_000
TOTAL_STEPS = 1_000_000
TRAIN_FREQ = 4  # 4스텝마다 1번 학습

# 탐색
EPSILON_START = 1.0
EPSILON_END = 0.01
EPSILON_DECAY_STEPS = 100_000

# 평가 및 저장
EVAL_FREQ = 50_000
EVAL_EPISODES = 5
SAVE_FREQ = 100_000
LOG_FREQ = 1_000

# 디바이스
if torch.cuda.is_available():
    DEVICE = "cuda"
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"

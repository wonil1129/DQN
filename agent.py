import numpy as np
import torch
import torch.nn.functional as F

from config import (
    BATCH_SIZE,
    DEVICE,
    EPSILON_DECAY_STEPS,
    EPSILON_END,
    EPSILON_START,
    GAMMA,
    LR,
    REPLAY_SIZE,
    TARGET_UPDATE_FREQ,
)
from model import DQNNetwork
from replay_buffer import ReplayBuffer


class DoubleDQNAgent:
    def __init__(self, n_actions: int):
        self.n_actions = n_actions
        self.step_count = 0
        self.epsilon = EPSILON_START

        self.online_net = DQNNetwork(n_actions).to(DEVICE)
        self.target_net = DQNNetwork(n_actions).to(DEVICE)
        self.sync_target()
        self.target_net.eval()

        self.optimizer = torch.optim.Adam(self.online_net.parameters(), lr=LR)
        self.replay_buffer = ReplayBuffer(REPLAY_SIZE)

    def select_action(self, state: np.ndarray, eval_mode: bool = False) -> int:
        if not eval_mode and np.random.random() < self.epsilon:
            return np.random.randint(self.n_actions)

        with torch.no_grad():
            state_t = torch.tensor(state, device=DEVICE).unsqueeze(0)
            q_values = self.online_net(state_t)
            return q_values.argmax(dim=1).item()

    def update_epsilon(self):
        self.epsilon = max(
            EPSILON_END,
            EPSILON_START
            - self.step_count * (EPSILON_START - EPSILON_END) / EPSILON_DECAY_STEPS,
        )

    def learn(self) -> float:
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(
            BATCH_SIZE
        )

        # Q(s, a) - online 네트워크로 현재 Q값 계산
        q_values = self.online_net(states).gather(1, actions).squeeze(1)

        with torch.no_grad():
            # Double DQN: online이 행동 선택, target이 가치 평가
            next_actions = self.online_net(next_states).argmax(dim=1, keepdim=True)
            next_q = self.target_net(next_states).gather(1, next_actions).squeeze(1)
            target = rewards + GAMMA * next_q * (1.0 - dones)

        loss = F.smooth_l1_loss(q_values, target)

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.online_net.parameters(), max_norm=10)
        self.optimizer.step()

        return loss.item()

    def sync_target(self):
        self.target_net.load_state_dict(self.online_net.state_dict())

    def save_checkpoint(self, path: str):
        torch.save(
            {
                "online_net": self.online_net.state_dict(),
                "target_net": self.target_net.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "step_count": self.step_count,
                "epsilon": self.epsilon,
            },
            path,
        )

    def load_checkpoint(self, path: str):
        checkpoint = torch.load(path, map_location=DEVICE, weights_only=True)
        self.online_net.load_state_dict(checkpoint["online_net"])
        self.target_net.load_state_dict(checkpoint["target_net"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.step_count = checkpoint["step_count"]
        self.epsilon = checkpoint["epsilon"]

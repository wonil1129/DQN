import numpy as np
import torch

from config import DEVICE, IMG_SIZE, FRAME_STACK


class ReplayBuffer:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.pos = 0
        self.size = 0

        h, w = IMG_SIZE
        self.states = np.zeros((capacity, FRAME_STACK, h, w), dtype=np.uint8)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_states = np.zeros((capacity, FRAME_STACK, h, w), dtype=np.uint8)
        self.dones = np.zeros(capacity, dtype=np.bool_)

    def push(self, state, action, reward, next_state, done):
        self.states[self.pos] = state
        self.actions[self.pos] = action
        self.rewards[self.pos] = reward
        self.next_states[self.pos] = next_state
        self.dones[self.pos] = done

        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int):
        indices = np.random.randint(0, self.size, size=batch_size)

        states = torch.tensor(self.states[indices], device=DEVICE)
        actions = torch.tensor(self.actions[indices], device=DEVICE).unsqueeze(1)
        rewards = torch.tensor(self.rewards[indices], device=DEVICE)
        next_states = torch.tensor(self.next_states[indices], device=DEVICE)
        dones = torch.tensor(self.dones[indices], dtype=torch.float32, device=DEVICE)

        return states, actions, rewards, next_states, dones

    def __len__(self):
        return self.size

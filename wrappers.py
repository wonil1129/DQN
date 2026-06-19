import collections

import ale_py
import cv2
import gymnasium as gym
import numpy as np

gym.register_envs(ale_py)

from config import FRAME_SKIP, FRAME_STACK, IMG_SIZE


class NoopResetWrapper(gym.Wrapper):
    """reset 시 랜덤 no-op 실행으로 시작 상태 다양화."""

    def __init__(self, env, noop_max=30):
        super().__init__(env)
        self.noop_max = noop_max
        self.noop_action = 0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        noops = np.random.randint(1, self.noop_max + 1)
        for _ in range(noops):
            obs, _, terminated, truncated, info = self.env.step(self.noop_action)
            if terminated or truncated:
                obs, info = self.env.reset(**kwargs)
        return obs, info


class MaxAndSkipWrapper(gym.Wrapper):
    """프레임 스킵 + 마지막 2프레임 max (깜빡임 방지)."""

    def __init__(self, env, skip=FRAME_SKIP):
        super().__init__(env)
        self.skip = skip
        self._obs_buffer = np.zeros((2,) + env.observation_space.shape, dtype=np.uint8)

    def step(self, action):
        total_reward = 0.0
        terminated = truncated = False
        for i in range(self.skip):
            obs, reward, terminated, truncated, info = self.env.step(action)
            total_reward += reward
            if i == self.skip - 2:
                self._obs_buffer[0] = obs
            if i == self.skip - 1:
                self._obs_buffer[1] = obs
            if terminated or truncated:
                break
        max_frame = self._obs_buffer.max(axis=0)
        return max_frame, total_reward, terminated, truncated, info


class FireResetWrapper(gym.Wrapper):
    """Breakout에서 공 발사를 위해 FIRE 액션 자동 실행."""

    def __init__(self, env):
        super().__init__(env)
        assert env.unwrapped.get_action_meanings()[1] == "FIRE"

    def reset(self, **kwargs):
        self.env.reset(**kwargs)
        obs, _, terminated, truncated, _ = self.env.step(1)  # FIRE
        if terminated or truncated:
            obs, _ = self.env.reset(**kwargs)
        return obs, {}


class GrayscaleResizeWrapper(gym.ObservationWrapper):
    """RGB → 그레이스케일, 84x84 리사이즈."""

    def __init__(self, env):
        super().__init__(env)
        h, w = IMG_SIZE
        self.observation_space = gym.spaces.Box(
            low=0, high=255, shape=(h, w), dtype=np.uint8
        )

    def observation(self, obs):
        gray = cv2.cvtColor(obs, cv2.COLOR_RGB2GRAY)
        resized = cv2.resize(gray, IMG_SIZE, interpolation=cv2.INTER_AREA)
        return resized


class FrameStackWrapper(gym.Wrapper):
    """최근 N프레임을 스택. 출력 shape: (N, H, W)."""

    def __init__(self, env, n_frames=FRAME_STACK):
        super().__init__(env)
        self.n_frames = n_frames
        self.frames = collections.deque(maxlen=n_frames)
        h, w = IMG_SIZE
        self.observation_space = gym.spaces.Box(
            low=0, high=255, shape=(n_frames, h, w), dtype=np.uint8
        )

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        for _ in range(self.n_frames):
            self.frames.append(obs)
        return np.stack(self.frames, axis=0), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.frames.append(obs)
        return np.stack(self.frames, axis=0), reward, terminated, truncated, info


def make_env(env_name=None, render_mode=None):
    """전처리 래퍼가 적용된 Atari 환경 생성."""
    from config import ENV_NAME

    if env_name is None:
        env_name = ENV_NAME

    env = gym.make(env_name, render_mode=render_mode)
    env = NoopResetWrapper(env)
    env = MaxAndSkipWrapper(env)
    env = FireResetWrapper(env)
    env = GrayscaleResizeWrapper(env)
    env = FrameStackWrapper(env)
    return env

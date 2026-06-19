import argparse

import numpy as np

from config import EVAL_EPISODES
from wrappers import make_env


def evaluate(agent, env_name=None, n_episodes=EVAL_EPISODES, render=False):
    """에이전트 성능 평가. 평균 보상 반환."""
    render_mode = "human" if render else None
    env = make_env(env_name=env_name, render_mode=render_mode)
    rewards = []

    for _ in range(n_episodes):
        state, _ = env.reset()
        episode_reward = 0.0
        done = False

        while not done:
            action = agent.select_action(state, eval_mode=True)
            state, reward, terminated, truncated, _ = env.step(action)
            episode_reward += reward
            done = terminated or truncated

        rewards.append(episode_reward)

    env.close()
    return np.mean(rewards)


def main():
    parser = argparse.ArgumentParser(description="Double DQN 평가")
    parser.add_argument("--checkpoint", type=str, required=True, help="체크포인트 경로")
    parser.add_argument("--episodes", type=int, default=10, help="평가 에피소드 수")
    parser.add_argument("--render", action="store_true", help="화면 렌더링")
    parser.add_argument("--record", action="store_true", help="영상 녹화")
    args = parser.parse_args()

    import gymnasium as gym
    from agent import DoubleDQNAgent

    env = make_env()
    n_actions = env.action_space.n
    env.close()

    agent = DoubleDQNAgent(n_actions)
    agent.load_checkpoint(args.checkpoint)
    print(f"체크포인트 로드: {args.checkpoint} (step={agent.step_count})")

    if args.record:
        from datetime import datetime

        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        record_env = make_env(render_mode="rgb_array")
        record_env = gym.wrappers.RecordVideo(
            record_env, video_folder="runs/videos", name_prefix=f"eval-{timestamp}"
        )
        state, _ = record_env.reset()
        episode_reward = 0.0
        done = False
        while not done:
            action = agent.select_action(state, eval_mode=True)
            state, reward, terminated, truncated, _ = record_env.step(action)
            episode_reward += reward
            done = terminated or truncated
        record_env.close()
        print(f"녹화 완료 (runs/videos/) | Reward: {episode_reward:.0f}")
    else:
        avg = evaluate(agent, n_episodes=args.episodes, render=args.render)
        print(f"평균 보상 ({args.episodes} 에피소드): {avg:.1f}")


if __name__ == "__main__":
    main()

import argparse
import os
import time

from torch.utils.tensorboard import SummaryWriter

from config import (
    EVAL_FREQ,
    LOG_FREQ,
    MIN_REPLAY,
    SAVE_FREQ,
    TARGET_UPDATE_FREQ,
    TOTAL_STEPS,
    TRAIN_FREQ,
)
from agent import DoubleDQNAgent
from evaluate import evaluate
from wrappers import make_env


def train(resume_path: str = None):
    env = make_env()
    n_actions = env.action_space.n
    agent = DoubleDQNAgent(n_actions)

    run_dir = "runs"
    os.makedirs(run_dir, exist_ok=True)
    writer = SummaryWriter(run_dir)

    if resume_path:
        agent.load_checkpoint(resume_path)
        print(f"체크포인트 로드: {resume_path} (step={agent.step_count})")

    best_episode_reward = -float("inf")

    state, _ = env.reset()
    episode_reward = 0.0
    episode_count = 0
    episode_start = time.time()

    for step in range(agent.step_count, TOTAL_STEPS):
        action = agent.select_action(state)
        next_state, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        clipped_reward = max(-1.0, min(reward, 1.0))
        agent.replay_buffer.push(state, action, clipped_reward, next_state, done)

        state = next_state
        episode_reward += reward
        agent.step_count = step + 1
        agent.update_epsilon()

        # 학습 (4스텝마다 1번)
        if len(agent.replay_buffer) >= MIN_REPLAY and step % TRAIN_FREQ == 0:
            loss = agent.learn()
            if step % LOG_FREQ == 0:
                writer.add_scalar("train/loss", loss, step)
                writer.add_scalar("train/epsilon", agent.epsilon, step)

        # 타겟 네트워크 동기화
        if step % TARGET_UPDATE_FREQ == 0:
            agent.sync_target()

        # 에피소드 종료
        if done:
            episode_count += 1
            elapsed = time.time() - episode_start
            writer.add_scalar("train/episode_reward", episode_reward, step)
            writer.add_scalar("train/episode_length", elapsed, step)

            if episode_reward > best_episode_reward:
                best_episode_reward = episode_reward
                best_path = os.path.join(run_dir, "checkpoint_best.pt")
                agent.save_checkpoint(best_path)
                print(
                    f"★ 최고 보상 모델 저장: {best_path} "
                    f"(reward={episode_reward:.0f}, step={step:,})"
                )

            if episode_count % 10 == 0:
                print(
                    f"Episode {episode_count} | "
                    f"Step {step:,} | "
                    f"Reward {episode_reward:.0f} | "
                    f"Epsilon {agent.epsilon:.3f} | "
                    f"Best {best_episode_reward:.0f}"
                )

            state, _ = env.reset()
            episode_reward = 0.0
            episode_start = time.time()

        # 평가
        if step > 0 and step % EVAL_FREQ == 0:
            avg_reward = evaluate(agent)
            writer.add_scalar("eval/avg_reward", avg_reward, step)
            print(f"[Eval] Step {step:,} | Avg Reward: {avg_reward:.1f}")

        # 체크포인트 저장
        if step > 0 and step % SAVE_FREQ == 0:
            path = os.path.join(run_dir, f"checkpoint_{step}.pt")
            agent.save_checkpoint(path)
            print(f"체크포인트 저장: {path}")

    # 최종 저장
    final_path = os.path.join(run_dir, "checkpoint_final.pt")
    agent.save_checkpoint(final_path)
    print(f"학습 완료. 최종 체크포인트: {final_path}")

    env.close()
    writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Double DQN Atari Breakout 학습")
    parser.add_argument("--resume", type=str, default=None, help="체크포인트 경로")
    args = parser.parse_args()
    train(resume_path=args.resume)

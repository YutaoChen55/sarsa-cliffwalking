import argparse
from pathlib import Path

import gymnasium as gym
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_Q_TABLE_PATH = PROJECT_ROOT / "checkpoints" / "q_table.npy"


def greedy_action(q_table, state):
    return int(np.argmax(q_table[state]))


def evaluate_one_episode(env, q_table, max_steps, seed=None):
    state, _ = env.reset(seed=seed)
    total_reward = 0.0
    episode_length = 0

    for _ in range(max_steps):
        action = greedy_action(q_table, state)
        next_state, reward, terminated, truncated, _ = env.step(action)

        total_reward += float(reward)
        episode_length += 1

        if terminated or truncated:
            break

        state = next_state

    return total_reward, episode_length


def evaluate(
    env_name="CliffWalking-v1",
    episodes=100,
    max_steps=1000,
    seed=42,
    q_table_path=DEFAULT_Q_TABLE_PATH,
):
    q_table = np.load(q_table_path)
    q_table_before = q_table.copy()
    env = gym.make(env_name)
    returns = np.zeros(episodes, dtype=np.float32)
    lengths = np.zeros(episodes, dtype=np.int32)

    try:
        for episode in range(episodes):
            returns[episode], lengths[episode] = evaluate_one_episode(
                env=env,
                q_table=q_table,
                max_steps=max_steps,
                seed=seed + episode,
            )
    finally:
        env.close()

    if not np.array_equal(q_table, q_table_before):
        raise RuntimeError("Evaluation modified the Q table")

    return returns, lengths


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a trained SARSA Q table")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--q-table-path", type=Path, default=DEFAULT_Q_TABLE_PATH)
    return parser.parse_args()


def main():
    args = parse_args()
    returns, lengths = evaluate(
        env_name="CliffWalking-v1",
        episodes=args.episodes,
        max_steps=args.max_steps,
        seed=args.seed,
        q_table_path=args.q_table_path,
    )

    print(f"episodes: {len(returns)}")
    print(f"mean return: {returns.mean():.2f}")
    print(f"mean length: {lengths.mean():.2f}")
    print("q table unchanged: True")


if __name__ == "__main__":
    main()

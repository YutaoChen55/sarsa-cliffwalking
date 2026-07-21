import argparse
from pathlib import Path

import gymnasium as gym
import numpy as np

try:
    from .sarsa import epsilon_greedy, initialize_q_table, sarsa_update
except ImportError:
    from sarsa import epsilon_greedy, initialize_q_table, sarsa_update


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_Q_TABLE_PATH = PROJECT_ROOT / "checkpoints" / "q_table.npy"
DEFAULT_STATS_PATH = PROJECT_ROOT / "results" / "training_stats.npz"


def train_one_episode(
    env,
    q_table,
    alpha,
    gamma,
    epsilon,
    rng,
    max_steps,
    seed=None,
    debug=False,
):
    state, _ = env.reset(seed=seed)
    action = epsilon_greedy(q_table, state, epsilon, rng)

    total_reward = 0.0
    episode_length = 0

    for step in range(max_steps):
        next_state, reward, terminated, truncated, _ = env.step(action)

        if terminated:
            next_action = None
        else:
            next_action = epsilon_greedy(q_table, next_state, epsilon, rng)

        td_error = sarsa_update(
            q_table=q_table,
            state=state,
            action=action,
            reward=reward,
            next_state=next_state,
            next_action=next_action,
            alpha=alpha,
            gamma=gamma,
            terminated=terminated,
        )

        total_reward += float(reward)
        episode_length += 1

        if debug:
            print(
                f"step={step}, state={state}, action={action}, "
                f"reward={reward}, next_state={next_state}, "
                f"next_action={next_action}, terminated={terminated}, "
                f"truncated={truncated}, td_error={td_error}"
            )

        if terminated or truncated:
            break

        state = next_state
        action = next_action

    return total_reward, episode_length


def train(
    env_name="CliffWalking-v1",
    episodes=5000,
    alpha=0.5,
    gamma=0.9,
    epsilon=0.1,
    max_steps=1000,
    seed=42,
    debug=False,
    q_table_path=DEFAULT_Q_TABLE_PATH,
    stats_path=DEFAULT_STATS_PATH,
):
    env = gym.make(env_name)
    rng = np.random.default_rng(seed)

    q_table = initialize_q_table(
        env.observation_space.n,
        env.action_space.n,
    )
    returns = np.zeros(episodes, dtype=np.float32)
    lengths = np.zeros(episodes, dtype=np.int32)

    try:
        for episode in range(episodes):
            episode_return, episode_length = train_one_episode(
                env=env,
                q_table=q_table,
                alpha=alpha,
                gamma=gamma,
                epsilon=epsilon,
                rng=rng,
                max_steps=max_steps,
                seed=seed + episode,
                debug=debug,
            )
            returns[episode] = episode_return
            lengths[episode] = episode_length
    finally:
        env.close()

    q_table_path = Path(q_table_path)
    stats_path = Path(stats_path)
    q_table_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.parent.mkdir(parents=True, exist_ok=True)

    np.save(q_table_path, q_table)
    np.savez(stats_path, returns=returns, lengths=lengths)

    return q_table, returns, lengths


def parse_args():
    parser = argparse.ArgumentParser(description="Train SARSA on a Gymnasium environment")
    parser.add_argument("--episodes", type=int, default=5000)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--gamma", type=float, default=0.9)
    parser.add_argument("--epsilon", type=float, default=0.1)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--q-table-path", type=Path, default=DEFAULT_Q_TABLE_PATH)
    parser.add_argument("--stats-path", type=Path, default=DEFAULT_STATS_PATH)
    return parser.parse_args()


def main():
    args = parse_args()
    _, returns, lengths = train(
        env_name="CliffWalking-v1",
        episodes=args.episodes,
        alpha=args.alpha,
        gamma=args.gamma,
        epsilon=args.epsilon,
        max_steps=args.max_steps,
        seed=args.seed,
        debug=args.debug,
        q_table_path=args.q_table_path,
        stats_path=args.stats_path,
    )

    window = min(100, len(returns))
    print(f"episodes: {len(returns)}")
    print(f"mean return (last {window}): {returns[-window:].mean():.2f}")
    print(f"mean length (last {window}): {lengths[-window:].mean():.2f}")
    print(f"q table saved to: {args.q_table_path}")
    print(f"training stats saved to: {args.stats_path}")


if __name__ == "__main__":
    main()

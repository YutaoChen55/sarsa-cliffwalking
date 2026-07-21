import numpy as np
import gymnasium as gym
from sarsa import sarsa_update, initialize_q_table, epsilon_greedy

def train_one_episode(env, q_table, alpha, gamma, epsilon, rng, max_steps, debug=False):
    state, _ = env.reset()
    action = epsilon_greedy(q_table, state, epsilon, rng)

    total_reward = 0.0

    for step in range(max_steps):
        next_state, reward, terminated, truncated, info = env.step(action)
        next_action = epsilon_greedy(q_table, next_state, epsilon, rng)

        q_value = sarsa_update(
            q_table,
            state,
            action,
            reward,
            next_state,
            next_action,
            alpha,
            gamma,
            terminated,
        )

        total_reward += reward

        if debug:
            print(f"step: {step}, state: {state}, action: {action}, reward: {reward}, next_state: {next_state}, next_action: {next_action}, q_value: {q_value}")

        if terminated or truncated:
            break

        state = next_state
        action = next_action

    return total_reward
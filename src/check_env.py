import gymnasium as gym


env = gym.make("CliffWalking-v1")

print("observation_space:", env.observation_space)
print("action_space:", env.action_space)

state, info = env.reset(seed=42)

print("initial state:", state)
print("info:", info)
print("state is valid:", env.observation_space.contains(state))

for step in range(10):
    action = env.action_space.sample()
    print("action:", action)

    next_state, reward, terminated, truncated, info = env.step(action)

    print("next_state:", next_state)
    print("reward:", reward)
    print("terminated:", terminated)
    print("truncated:", truncated)

    state = next_state

    if terminated or truncated:
        print("episode ended")
        break
env.close()
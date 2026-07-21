import numpy as np


def initialize_q_table(num_states, num_actions):
    q_table = np.zeros(
        (num_states, num_actions),
        dtype=np.float32,
    )
    return q_table


# if __name__ == "__main__":
#     q_table = initialize_q_table(48, 4)

#     print("shape:", q_table.shape)
#     print("dtype:", q_table.dtype)
#     print("state 36:", q_table[36])
#     print("q(36, 0):", q_table[36, 0])

def epsilon_greedy(q_table, state, epsilon, rng):
    action_values = q_table[state]
    random_value = rng.random()

    if random_value < epsilon:
        num_actions = q_table.shape[1]
        action = rng.integers(num_actions)
    else:
        max_value = np.max(action_values)
        best_actions = np.flatnonzero(action_values == max_value)
        action = rng.choice(best_actions)
    return int(action)

if __name__ == "__main__":
    q_table = initialize_q_table(48, 4)
    q_table[36] = [0.0, 2.0, 1.0, -1.0]

    rng = np.random.default_rng(42)

    actions = []

    for _ in range(10):
        action = epsilon_greedy(q_table, 36, 0.0, rng)
        actions.append(action)

    print("actions:", actions)
    print("q values:", q_table[36])

def sarsa_update(
    q_table,
    state,
    action,
    reward,
    next_state,
    next_action,
    alpha,
    gamma,
    terminated,
) -> float:
    current_q = q_table[state, action]

    if terminated:
        target = reward
    else:
        target = reward + gamma * q_table[next_state, next_action]

    td_error = target - current_q
    q_table[state, action] = current_q + alpha * td_error
    return float(td_error)


if __name__ == "__main__":
    print("=" * 50)
    print("验收案例 A：非终止转移")
    print("=" * 50)
    
    # 测试案例 A：非终止状态
    # Q(state, action) = 1.0
    # reward = -1.0
    # Q(next_state, next_action) = 3.0
    # alpha = 0.5
    # gamma = 0.9
    # terminated = False
    
    # 期望结果：
    # target = -1.0 + 0.9 * 3.0 = 1.7
    # td_error = 1.7 - 1.0 = 0.7
    # 新 Q 值 = 1.0 + 0.5 * 0.7 = 1.35
    
    print("初始状态：")
    # 创建一个Q表，设置初始值
    q_table = np.array([
        [1.0, 0.0, 0.0, 0.0],  # 状态0
        [0.0, 3.0, 0.0, 0.0]   # 状态1
    ])
    print(f"Q表:\n{q_table}")
    print(f"Q(state, action) = {q_table[0, 0]:.1f}")
    print(f"Q(next_state, next_action) = {q_table[1, 1]:.1f}")
    
    print("\n执行SARSA更新：")
    td_error = sarsa_update(
        q_table=q_table,
        state=0,
        action=0,
        reward=-1.0,
        next_state=1,
        next_action=1,
        alpha=0.5,
        gamma=0.9,
        terminated=False
    )
    
    print(f"计算的 TD误差 = {td_error:.2f}")
    print(f"期望的 TD误差 = 0.70")
    print(f"更新后的 Q(state, action) = {q_table[0, 0]:.2f}")
    print(f"期望的 Q值 = 1.35")
    
    # 验证结果
    assert abs(td_error - 0.7) < 0.001, f"TD误差错误！期望0.7，实际{td_error:.3f}"
    assert abs(q_table[0, 0] - 1.35) < 0.001, f"Q值错误！期望1.35，实际{q_table[0, 0]:.3f}"
    print("✅ 验收案例A通过！")
    
    print("\n" + "=" * 50)
    print("验收案例 B：终止转移")
    print("=" * 50)
    
    # 测试案例 B：终止状态
    # Q(state, action) = 1.0
    # reward = -1.0
    # Q(next_state, next_action) = 999.0（但因为是终止状态，会被忽略）
    # alpha = 0.5
    # gamma = 0.9
    # terminated = True
    
    # 期望结果：
    # target = -1.0（因为终止，没有未来奖励）
    # td_error = -1.0 - 1.0 = -2.0
    # 新 Q 值 = 1.0 + 0.5 * -2.0 = 0.0
    
    print("初始状态：")
    q_table = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 999.0, 0.0, 0.0]  # 即使next_q很大，但terminated=True会忽略
    ])
    print(f"Q表:\n{q_table}")
    print(f"Q(state, action) = {q_table[0, 0]:.1f}")
    print(f"Q(next_state, next_action) = {q_table[1, 1]:.1f} (会被忽略)")
    print(f"terminated = True (终止状态，没有未来奖励)")
    
    print("\n执行SARSA更新：")
    td_error = sarsa_update(
        q_table=q_table,
        state=0,
        action=0,
        reward=-1.0,
        next_state=1,
        next_action=1,
        alpha=0.5,
        gamma=0.9,
        terminated=True  # 关键：终止状态
    )
    
    print(f"计算的 TD误差 = {td_error:.2f}")
    print(f"期望的 TD误差 = -2.00")
    print(f"更新后的 Q(state, action) = {q_table[0, 0]:.2f}")
    print(f"期望的 Q值 = 0.00")
    print(f"注意：虽然 Q(next_state, next_action) = 999.0")
    print(f"      但因为 terminated=True，使用了 next_q = 0")
    
    # 验证结果
    assert abs(td_error - (-2.0)) < 0.001, f"TD误差错误！期望-2.0，实际{td_error:.3f}"
    assert abs(q_table[0, 0] - 0.0) < 0.001, f"Q值错误！期望0.0，实际{q_table[0, 0]:.3f}"
    print("✅ 验收案例B通过！")
    
    print("\n" + "=" * 50)
    print("对比两个案例")
    print("=" * 50)
    print("案例A (非终止): 使用 Q(next_state, next_action) = 3.0")
    print("  结果: Q值从 1.0 → 1.35 (增加了0.35)")
    print()
    print("案例B (终止): 忽略 Q(next_state, next_action) = 999.0")
    print("  结果: Q值从 1.0 → 0.0 (减少了1.0)")
    print()
    print("这正是终止状态处理的关键：")
    print("  - 终止状态：没有未来奖励，next_q = 0")
    print("  - 非终止状态：使用实际的下一个Q值")
    print("✅ 所有测试通过！")

# 预期行为与接口合同

这份文档先定义“正确是什么”，再由你编写实现。函数名、参数和返回值先保持一致，这样调试时可以只讨论行为，不同时争论接口设计。

当前只实现正在进行的阶段。不要一次创建所有文件。

## 1. 环境冒烟测试

文件：`src/check_env.py`

预期行为：

- 创建 `CliffWalking-v1`；
- 使用 `reset(seed=42)` 开始 episode；
- 从环境读取状态数和动作数，不手写常数；
- 连续执行少量随机动作；
- 每一步打印 `state`、`action`、`reward`、`next_state`、`terminated` 和 `truncated`；
- 遇到 `terminated` 或 `truncated` 时停止；
- 无论是否报错都关闭环境。

验收事实：

- observation space 是离散空间，共 48 个状态；
- action space 是离散空间，共 4 个动作；
- 初始状态是整数并处于 `[0, 47]`；
- 随机动作是整数并处于 `[0, 3]`；
- reward 可以转换为有限浮点数；
- `terminated` 和 `truncated` 是布尔值。

这一步不创建 Q 表，不实现 SARSA，也不训练。

## 2. Q 表

文件：`src/sarsa.py`

建议接口：

```text
initialize_q_table(num_states, num_actions) -> q_table
```

预期行为：

- 返回 NumPy 二维数组；
- shape 为 `(num_states, num_actions)`；
- dtype 是浮点类型；
- 初始值全部为 `0.0`；
- 不在函数内部假设 CliffWalking 一定是 48 个状态和 4 个动作。

验收案例：

```text
输入：num_states=3, num_actions=2
输出：shape=(3, 2)，六个元素全部为 0.0
```

## 3. epsilon-greedy 动作选择

文件：`src/sarsa.py`

建议接口：

```text
epsilon_greedy(q_table, state, epsilon, rng) -> action
```

`rng` 使用 `numpy.random.Generator`，由训练入口创建并传入。函数内部不重新设置 seed。

预期行为：

- 以 epsilon 的概率在全部动作中随机探索；
- 以 `1 - epsilon` 的概率从最大 Q 值动作中选择；
- 多个动作并列最大时，在这些动作中随机选择，避免固定偏向编号最小的动作；
- 返回 Python 整数或 NumPy 整数；
- 不修改 Q 表。

验收案例 A：唯一最大值

```text
q_table[state] = [0.0, 2.0, 1.0, -1.0]
epsilon = 0.0
预期：action 始终为 1
```

验收案例 B：完全探索

```text
q_table[state] = [0.0, 2.0, 1.0, -1.0]
epsilon = 1.0
预期：重复选择时动作始终在 [0, 3]，并且不会永远只有动作 1
```

验收案例 C：最大值并列

```text
q_table[state] = [3.0, 1.0, 3.0, -1.0]
epsilon = 0.0
预期：只能选择动作 0 或 2；重复选择时两个动作都应有机会出现
```

## 4. SARSA 单步更新

文件：`src/sarsa.py`

建议接口：

```text
sarsa_update(
    q_table,
    state,
    action,
    reward,
    next_state,
    next_action,
    alpha,
    gamma,
    terminated,
) -> td_error
```

预期行为：

- 原地更新且只更新 `q_table[state, action]`；
- 非终止转移的 target 为 `reward + gamma * Q(next_state, next_action)`；
- 终止转移的 target 只有 `reward`，忽略下一状态 Q 值；
- 更新量为 `alpha * td_error`；
- 返回更新前计算出的 `td_error`，方便调试；
- 不选择动作，不调用环境，不重置随机种子。

验收案例 A：非终止转移

```text
Q(state, action) = 1.0
reward = -1.0
Q(next_state, next_action) = 3.0
alpha = 0.5
gamma = 0.9
terminated = False

target   = -1.0 + 0.9 * 3.0 = 1.7
td_error = 1.7 - 1.0 = 0.7
新 Q 值  = 1.0 + 0.5 * 0.7 = 1.35
```

验收案例 B：终止转移

```text
Q(state, action) = 1.0
reward = -1.0
Q(next_state, next_action) = 999.0
alpha = 0.5
gamma = 0.9
terminated = True

target   = -1.0
td_error = -1.0 - 1.0 = -2.0
新 Q 值  = 1.0 + 0.5 * -2.0 = 0.0
```

案例 B 中的 `999.0` 专门用于证明终止状态没有 bootstrap。

## 5. 单回合训练

文件：`src/train.py`

建议接口：

```text
train_one_episode(env, q_table, alpha, gamma, epsilon, rng, max_steps, debug=False)
    -> episode_return, episode_length
```

预期顺序：

1. reset 环境得到 `state`；
2. 用 epsilon-greedy 选择当前 `action`；
3. 执行动作，得到下一状态和结束信息；
4. 如果不是 `terminated`，为下一状态选择 `next_action`；
5. 调用 SARSA 单步更新；
6. 累加 reward 和步数；
7. 若 `terminated` 或 `truncated`，结束 episode；
8. 否则令 `state = next_state`、`action = next_action`，继续下一步；
9. 达到 `max_steps` 时强制停止，避免死循环。

关键不变量：同一个 `next_action` 既用于 SARSA target，也必须成为下一轮真正执行的当前动作。这正是 on-policy SARSA 的核心。

当 `debug=True` 时，每一步至少输出：

```text
step, state, action, reward, next_state, next_action,
terminated, truncated, old_q, target, td_error, new_q
```

当 `debug=False` 时，不打印逐步日志。

## 6. 多回合训练

多回合入口在单回合函数通过验收后再实现。

预期行为：

- Q 表只初始化一次；
- 每个 episode 都重新 reset 环境；
- 返回每回合 return 和 length，二者长度等于 episode 数；
- 相同配置和 seed 能复现相同结果；
- 支持保存 Q 表和训练统计；
- 长期训练不输出逐步日志。

## 7. 独立评估

文件：`src/evaluate.py`

预期行为：

- 使用已经训练好的 Q 表；
- 使用贪心策略，不进行 epsilon 探索；
- 不修改 Q 表；
- 不调用 SARSA 更新；
- 设置最大步数；
- 输出多回合平均 return 和平均 length。

评估前复制一份 Q 表，评估后比较两份数组完全相同，可以检查评估是否意外训练。

## 实现边界

SARSA 阶段暂时不使用类、配置框架、神经网络、TensorBoard、并行环境或复杂命令行库。先把小函数、测试、训练和评估边界做清楚，再把这些经验迁移到 PPO。


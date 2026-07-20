# Gymnasium 工作流

## 核心对象

Gymnasium 把强化学习问题包装成环境。智能体每一步向环境提供动作，环境返回新的观察、奖励和结束信息。

需要熟悉的接口：

- `gym.make(...)`：创建环境；
- `env.reset(seed=...)`：开始新 episode；
- `env.step(action)`：执行一个动作；
- `env.action_space`：动作空间；
- `env.observation_space`：观察空间；
- `env.close()`：释放环境资源。

`reset` 的返回值：

```text
observation, info
```

`step` 的返回值：

```text
next_observation, reward, terminated, truncated, info
```

其中：

- `terminated`：到达环境定义的终止状态；
- `truncated`：由于时间上限等外部条件停止；
- 一个 episode 在二者任意一个为真时结束；
- 是否进行 bootstrap 要区分真正终止和时间截断，这一点会在实现时专门处理。

## CliffWalking 的观察和动作

`CliffWalking-v1` 是离散环境：

- observation 是一个状态编号；
- action 是一个动作编号；
- Q 表可以用二维 NumPy 数组表示；
- Q 表形状由观察空间大小和动作空间大小确定，不应手写常数。

在写算法之前，先观察空间对象、随机动作、状态变化和奖励。不要依赖记忆猜测动作编号。

## 随机种子

为了复现实验，至少控制：

- 环境重置的 seed；
- 动作空间的 seed；
- NumPy 随机数生成器的 seed。

固定 seed 的意义是帮助定位问题，不是证明算法对所有随机性都稳定。最终实验应运行多个 seed。

## 训练与评估

训练阶段允许 epsilon-greedy 探索并更新 Q 表。评估阶段使用固定 Q 表和贪心动作，不允许继续更新。两者应由不同入口负责，避免评估结果被意外污染。


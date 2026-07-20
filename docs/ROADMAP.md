# 项目路线

不要同时推进多个阶段。每一阶段只有在“完成标准”全部满足后才进入下一阶段。

## 阶段 0：准备环境和熟悉仓库

任务：

- [x] 在项目根目录创建 `.venv`；
- [x] 安装 `requirements.txt`；
- [x] 确认项目 Python、Gymnasium 和 NumPy 可以导入；
- [ ] 阅读项目文档；
- [ ] 完成第一次 Git 提交。

完成标准：能说明虚拟环境解决了什么问题，并能使用 `git status` 查看仓库状态。

建议提交信息：

```text
chore: initialize SARSA learning project
```

## 阶段 1：Gymnasium 环境冒烟测试

计划创建：`src/check_env.py`

任务：

- [ ] 创建 `CliffWalking-v1`；
- [ ] 调用 `reset(seed=...)`；
- [ ] 使用随机动作调用 `step`；
- [ ] 打印状态、动作、奖励和结束标志；
- [ ] 正确关闭环境。

开始写代码前：阅读 `EXPECTED_BEHAVIOR.md` 的“环境冒烟测试”。

完成标准：能够解释 `observation`、`reward`、`terminated`、`truncated` 和 `info`。

建议提交信息：

```text
feat: add Gymnasium environment smoke test
```

## 阶段 2：SARSA 核心组件

计划创建：`src/sarsa.py`、`tests/test_sarsa.py`

任务：

- [ ] 初始化 Q 表；
- [ ] 实现 epsilon-greedy 动作选择；
- [ ] 实现一步 SARSA 更新；
- [ ] 用手算样例验证更新结果；
- [ ] 测试 epsilon 为 0 和 1 时的行为。

开始写代码前：阅读 `EXPECTED_BEHAVIOR.md` 的“Q 表”“epsilon-greedy”和“SARSA 单步更新”，先手算其中两个数值案例。

完成标准：核心组件不依赖完整训练循环也能独立测试。

建议提交信息：

```text
feat: implement SARSA core operations
test: cover action selection and value update
```

## 阶段 3：单回合训练与逐步调试

计划创建：`src/train.py`

任务：

- [ ] 串联环境和 SARSA 核心组件；
- [ ] 只运行一个 episode；
- [ ] 逐步输出 `(s, a, r, s', a')`；
- [ ] 输出更新前后的 Q 值；
- [ ] 设置单回合最大步数，防止意外死循环。

开始写代码前：把 `DEBUG_LOG.md` 中的当前实验设置为“单回合训练”，只允许 `episodes=1`。

完成标准：能从日志中找到任意一次更新对应的 SARSA 公式各项。

建议提交信息：

```text
feat: add single-episode SARSA training loop
```

## 阶段 4：完整训练与实验记录

计划扩展：`src/train.py`

任务：

- [ ] 支持 episode 数、学习率、gamma、epsilon 和 seed；
- [ ] 记录每个 episode 的回报与步数；
- [ ] 绘制训练曲线到 `results/`；
- [ ] 保存 Q 表到 `checkpoints/`；
- [ ] 至少运行三个随机种子。

进入条件：阶段 2 的手算案例全部通过，阶段 3 的单回合日志能够逐项解释。在此之前不调整超参数、不画长期训练曲线。

完成标准：训练曲线显示稳定趋势，重复实验结论一致，命令可以重新运行。

建议提交信息：

```text
feat: add reproducible SARSA training
```

## 阶段 5：独立评估

计划创建：`src/evaluate.py`

任务：

- [ ] 加载保存的 Q 表；
- [ ] 使用贪心策略，不进行训练更新；
- [ ] 统计平均回报和平均步数；
- [ ] 显示至少一条最终路径。

完成标准：评估结果不依赖训练过程中的临时变量，并且重复评估结果合理。

建议提交信息：

```text
feat: add greedy policy evaluation
```

## 阶段 6：整理与复盘

任务：

- [ ] 补齐测试；
- [ ] 清理仅用于临时调试的输出；
- [ ] 在 README 中记录实验配置和结果；
- [ ] 解释 SARSA 为什么是 on-policy；
- [ ] 列出实现过程中遇到的三个问题及定位方法。

完成标准：另一个人只看 README 就能安装、训练、评估并理解结果。

建议提交信息：

```text
docs: document SARSA experiment and findings
```

## 下一站

在相同环境中实现 Q-learning，只替换更新目标并做路径对比。随后进入 PyTorch 和 REINFORCE，不在表格算法阶段继续扩张项目规模。

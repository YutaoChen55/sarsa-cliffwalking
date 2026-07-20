# SARSA CliffWalking

这是从强化学习理论走向 PPO 工程的第一个练习项目。当前仓库只搭建工作流和目录，不包含算法代码；代码将在学习过程中逐步完成。

## 项目目标

在 Gymnasium 的 `CliffWalking-v1` 环境中从零实现表格型 SARSA，并形成一套可以迁移到后续 REINFORCE、Actor-Critic 和 PPO 项目的工程习惯。

完成后应当能够：

- 解释 Gymnasium 的 `reset` 和 `step` 接口；
- 独立实现 epsilon-greedy 和 SARSA 更新；
- 区分训练与评估；
- 用固定随机种子复现实验；
- 根据日志和测试定位“程序能运行但学不会”的问题；
- 使用 Git 保存清晰、可回退的学习过程。

## 目录结构

```text
sarsa-cliffwalking/
  README.md
  requirements.txt
  .gitignore
  docs/
    ROADMAP.md
    GYMNASIUM.md
    EXPECTED_BEHAVIOR.md
    DEBUGGING.md
    DEBUG_LOG.md
    GIT_WORKFLOW.md
  src/                 # 后续自己编写训练和评估代码
  tests/               # 后续自己编写自动化测试
  results/             # 训练曲线、评估数据，不提交生成文件
  checkpoints/         # Q 表等训练产物，不提交生成文件
```

## 推荐阅读顺序

1. [项目路线](docs/ROADMAP.md)
2. [Gymnasium 工作流](docs/GYMNASIUM.md)
3. [预期行为与接口合同](docs/EXPECTED_BEHAVIOR.md)
4. [调试流程](docs/DEBUGGING.md)
5. [调试记录](docs/DEBUG_LOG.md)
6. [Git 工作流](docs/GIT_WORKFLOW.md)

## 环境准备

在项目根目录使用 PowerShell：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

验证环境：

```powershell
python -c "import gymnasium, numpy; print(gymnasium.__version__, numpy.__version__)"
```

如果没有激活虚拟环境，也可以明确使用项目内的 Python：

```powershell
.\.venv\Scripts\python.exe -c "import gymnasium, numpy; print(gymnasium.__version__, numpy.__version__)"
```

## 学习规则

- 每次只实现路线图中的一个阶段；
- 先阅读 `EXPECTED_BEHAVIOR.md` 中对应的合同，再写代码；
- 每完成一个可运行阶段就提交一次 Git；
- 训练结果异常时按调试清单排查，不盲目改超参数；
- 不直接复制完整实现，可以阅读参考资料后关闭资料再写；
- 每次调试都在 `DEBUG_LOG.md` 中记录“预期、实际、证据、结论”。

## 后续路线

```text
SARSA -> Q-learning 对照实验 -> REINFORCE -> Actor-Critic -> GAE -> PPO
```

SARSA 是工程训练项目，最终简历项目将是可复现、有基线对比和实验报告的 PPO 实现。

# Git 工作流

Git 提交是本地快照，不需要 GitHub。提交的目标是让每一步学习成果都可查看、可比较、可回退。

## 第一次使用

项目已经初始化 Git 仓库后，先查看状态：

```powershell
git status
```

如果 Git 提示缺少身份，只为当前仓库配置：

```powershell
git config user.name "你的名字"
git config user.email "你的邮箱"
```

不需要一开始就配置远程仓库或学习分支管理。

## 每次提交的固定流程

```powershell
git status
git diff
git add README.md
git add docs
git status
git commit -m "chore: initialize SARSA learning project"
git log --oneline
```

以后可以按文件精确添加。确定所有改动都属于同一个目标时，也可以使用：

```powershell
git add .
```

## 四个概念

- 工作区：正在编辑的文件；
- 暂存区：准备进入下一次提交的改动；
- commit：一个带说明的本地快照；
- remote：GitHub 等远程副本，本项目初期暂时不需要。

## 提交时机

满足下面三个条件再提交：

- 当前阶段的单一目标已经完成；
- 相关检查或测试已经通过；
- `git diff` 中没有临时打印、生成文件或无关改动。

不要按时间提交，也不要把多个不相关功能塞进一个提交。

## 提交信息

推荐格式：

```text
类型: 简短描述
```

常用类型：

- `chore`：环境和项目配置；
- `feat`：新增可运行功能；
- `fix`：修复错误；
- `test`：增加或修改测试；
- `docs`：文档和实验记录；
- `refactor`：行为不变的代码整理。

## 查看历史和改动

```powershell
git status
git diff
git diff --staged
git log --oneline
git show HEAD
```

现阶段先熟练这些只读命令。遇到错误提交时先确认当前状态，再决定如何处理，不使用破坏性回退命令。


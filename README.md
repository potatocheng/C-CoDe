# Minimal 3v3 Turn-Based Multi-Agent Tactics Env

一个用于多智能体强化学习实验的 Milestone 1 原型项目：只实现“最小但正确”的 3v3 回合制战术环境，不提前加入天气、复杂技能、资源系统、UI 或网络逻辑。

## 设计目标

- 主实现基于 PettingZoo `AECEnv`
- 额外提供一个很薄的 `ParallelEnv` 包装，方便接训练框架
- 6 个单位，固定顺序轮流行动
- 小尺寸方格地图，包含 `normal` / `blocked` 两类地形
- 动作仅包含 `stay`、四方向移动、基础攻击目标
- 提供局部观测与 `action_mask`
- 明确终局：一方全灭或达到 `max_turns`
- 逻辑与状态数据解耦，方便后续迭代到更复杂实验

## 项目结构

```text
C-CoDe/
├─ core/
│  ├─ config.py               # 最小配置面，JSON 加载
│  ├─ models.py               # UnitState / GameState / MapState / Action
│  └─ engine.py               # 纯环境逻辑：观测、mask、动作解析、结算
├─ envs/
│  ├─ tactical_3v3_aec.py     # PettingZoo AECEnv 主实现
│  └─ tactical_3v3_parallel.py# 轻量 ParallelEnv 包装
├─ configs/
│  └─ minimal_3v3.json        # 默认实验配置
├─ scripts/
│  ├─ smoke_test.py           # 随机跑几局的最小验证脚本
│  └─ train_stub.py           # 训练循环占位脚本
├─ tests/
│  └─ test_env.py             # 基础单元测试
├─ requirements.txt
└─ README.md
```

## 动作编码

离散动作总数为 `5 + 6 = 11`：

- `0`: `stay`
- `1`: `move up`
- `2`: `move down`
- `3`: `move left`
- `4`: `move right`
- `5..10`: 攻击固定单位顺序 `[blue_0, blue_1, blue_2, red_0, red_1, red_2]`

说明：

- 攻击自己、友军、死亡单位、超出攻击范围的目标都会被 `action_mask` 屏蔽
- Milestone 1 只暴露上述动作
- `Action` 数据结构里预留了 `SKILL` 类型，后续扩展技能时不需要重写环境主接口

## 观测设计

每个 agent 的 `observe(agent)` 返回：

- `observation["self"]`: 自身特征
- `observation["allies"]`: 2 个友军的局部特征
- `observation["enemies"]`: 3 个敌军的局部特征
- `observation["local_map"]`: 以自己为中心的局部窗口
- `action_mask`: 当前可执行动作掩码

这是一个最小局部观测设计：

- 只暴露视野范围内单位
- 不直接提供全局地图真值
- 但保留固定形状数组，便于后续直接接 RL 训练代码

## AEC 与 Parallel 的关系

- `AECEnv` 是主实现，因为这个游戏本质上是固定顺序的回合制
- `ParallelEnv` 只是一个适配层，它会按固定顺序把一组 joint actions 串行喂给 AEC 环境
- 这样做的好处是：规则逻辑仍然只有一份，训练框架如果更偏好并行接口，也可以直接接入

## 为什么这样设计

- 采用 `AECEnv`：固定行动顺序的回合制最自然，单步结算也更容易调试
- `core/engine.py` 保持纯逻辑：后续如果要换成 `ParallelEnv` 包装、self-play 框架或批量采样器，不需要重写状态转移逻辑
- 初始站位默认固定：Milestone 1 优先确保可复现和容易写测试，后续可在 `reset()` 中加随机出生点策略
- 技能只留接口占位：避免第一阶段把复杂度拉高，但不阻断后续能力扩展
- `train_stub.py` 故意只做 masked random rollout：先把采样与统计接口定稳，再逐步接入真正算法

## 安装

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## 运行 Smoke Test

```bash
python scripts/smoke_test.py
```

## 运行训练桩脚本

AEC 模式：

```bash
python scripts/train_stub.py --env-mode aec --episodes 5
```

Parallel 模式：

```bash
python scripts/train_stub.py --env-mode parallel --episodes 5
```

这个脚本当前不会训练模型，它的作用是：

- 演示如何读取观测和 `action_mask`
- 演示如何组织 episode rollout
- 输出每局的 winner、turns、steps、camp return

后续你可以直接在这里替换成 PPO、QMIX、MAPPO 或自定义策略。

## 运行测试

```bash
.venv\Scripts\python.exe -m pytest -q
```

## 后续可扩展方向

这些接口已经留出位置，但当前版本故意不实现复杂逻辑：

- 技能系统：在 `ActionType.SKILL` 和独立技能解析器上扩展
- 更丰富地图：在 `MapState` 上增加更多地形类型
- 随机出生点：在 `build_game_state()` 或 `reset()` 中引入受 seed 控制的采样
- 训练器接入：在 `scripts/train_stub.py` 中替换随机策略与回报统计

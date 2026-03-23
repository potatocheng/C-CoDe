# Minimal 3v3 Turn-Based Multi-Agent Tactics Env

用于多智能体强化学习实验的 Milestone 1 原型项目。当前版本聚焦“最小但正确”的 3v3 回合制战术环境，不提前引入天气、复杂技能、资源系统、UI 或联网逻辑。

## 设计目标

- 主实现基于 PettingZoo `AECEnv`
- 提供一个轻量 `ParallelEnv` 包装，方便接入不同训练框架
- 6 个单位，固定行动顺序轮流行动
- 小尺寸栅格地图，包含 `normal` / `blocked` 两类地形
- 动作只包含 `stay`、四方向移动、基础攻击目标
- 提供局部观察与 `action_mask`
- 明确终局：一方全灭或达到 `max_turns`
- 规则和状态逻辑解耦，方便后续扩展

## 项目结构

```text
C-CoDe/
├── core/
│   ├── config.py
│   ├── engine.py
│   ├── models.py
│   └── __init__.py
├── envs/
│   ├── tactical_3v3_aec.py
│   ├── tactical_3v3_parallel.py
│   └── __init__.py
├── configs/
│   └── minimal_3v3.json
├── scripts/
│   ├── acceptance_utils.py
│   ├── bulk_smoke_test.py
│   ├── replay_consistency_check.py
│   ├── smoke_test.py
│   └── train_stub.py
├── tests/
│   └── test_env.py
├── requirements.txt
└── README.md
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
- `Action` 数据结构中预留了 `SKILL` 分支，后续扩展技能时不需要改主接口

## 观察设计

每个 agent 的 `observe(agent)` 返回：

- `observation["self"]`: 自身特征
- `observation["allies"]`: 友军局部特征
- `observation["enemies"]`: 敌军局部特征
- `observation["local_map"]`: 以自身为中心的局部窗口
- `action_mask`: 当前可执行动作掩码

这是一个最小局部观察设计：

- 只暴露视野范围内单位
- 不直接提供全局地图真值
- 保留固定形状数组，方便直接接 RL 训练代码

## AEC 与 Parallel 的关系

- `AECEnv` 是主实现，因为这个游戏本质上是固定顺序的回合制
- `ParallelEnv` 是适配层，会把 joint actions 按当前行动者串行喂给同一套规则逻辑
- 这样规则只有一份，训练框架若更适合并行接口，也可以直接接入

## 为什么这样设计

- 采用 `AECEnv` 更贴合固定顺序回合制，也更容易调试单步结算
- `core/engine.py` 只保留纯规则逻辑，方便后续替换包装层或接 self-play / batch sampler
- 默认出生点和基础数值做了轻量调优，优先保证 Milestone 1 阶段的可复现性与 rollout 健康度
- `train_stub.py` 只做 masked random rollout，先把采样与统计接口稳定，再逐步接入真正算法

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

当前 `train_stub.py` 不训练模型，只演示：

- 如何读取观察与 `action_mask`
- 如何组织 episode rollout
- 如何输出 `winner`、`turns`、`steps`

## 运行测试

```bash
.venv\Scripts\python.exe -m pytest -q
```

## Milestone 1 验收方法

1. 运行批量 smoke test：

```bash
python scripts/bulk_smoke_test.py --episodes 1000
```

2. 运行 deterministic replay consistency check：

```bash
python scripts/replay_consistency_check.py
```

3. 运行完整测试：

```bash
.venv\Scripts\python.exe -m pytest -q
```

默认情况下：

- `bulk_smoke_test.py` 会使用 masked random policy 跑 1000 局
- 输出异常退出数、平均回合数、胜负平分布、非法动作尝试次数、`max_turn_rate`
- 当出现崩溃，或平均回合数过高，或大量对局持续拖到 `max_turns` 时返回非零退出码

通过标准：

- 1000 局随机 rollout 无崩溃
- deterministic replay 两次结果一致
- `pytest` 全绿
- 终局统计结果合理，无明显死循环
- 平均回合数处于可接受范围，且不总是拖到 `max_turns`

调试单局时可以加 `--verbose`：

```bash
python scripts/bulk_smoke_test.py --episodes 1 --verbose
python scripts/replay_consistency_check.py --verbose
```

`verbose` 模式会打印 `turn`、当前行动 agent、动作、合法性、HP 变化和终局原因，适合定位规则问题，不建议在 1000 局批量验收时开启。

## 后续可扩展方向

- 技能系统：扩展 `ActionType.SKILL` 与独立技能解析器
- 更丰富地图：在 `MapState` 上增加更多地形类型
- 随机出生点：在 `build_game_state()` 或 `reset()` 中引入受 seed 控制的采样
- 训练器接入：在 `scripts/train_stub.py` 中替换随机策略与回报统计

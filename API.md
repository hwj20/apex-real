# PGLPA 项目接口（12/2 夜更新）

一份方法代码，三种“世界”：仿真、真机、录像回放。方法只通过 `api.Backend` 和世界打交道，试验循环只有一个（`api.run_trial`），所以仿真里验证过的就是真机上跑的那份代码。

```
          methods.make("pglpa")              ← 方法（只有一份）
                   │  step(obs) → 决定 + 动作
            api.run_trial(...)               ← 试验循环（只有一份）
                   │  observe / spent / act / finish
   ┌───────────────┼──────────────────┐
SimBackend     RealBackend       ReplayBackend
 仿真的桌面       真机              真机录像回放（手臂不动）
```

## 后端要实现的调用（`pglpa/api.py`）

| 调用 | 含义 |
|---|---|
| `robot` | 机器人站在哪（`skills.RobotPose`），后端建好就有 |
| `now()` | 试验时钟，秒 |
| `observe()` | 下一帧感知结果 `Obs`（物体状态、相机位姿和内参、按需取图）；这一帧没东西可决定时返回 `None` |
| `spent(s)` | 方法刚才想了 s 秒。仿真据此把世界往前推；真机上时间自己会过去 |
| `act(action, method)` | 开始执行动作，不阻塞 |
| `cancel()` | 把已经出发的手叫回来（可选） |
| `finish(scenario, acted)` | 把试验跑完并判定结果：`{"outcome": {...}, "success": ...}` |

成功的判定只有一处：`api.success(scenario, outcome, acted, harmful)`。仿真里每次发射先在没人管的情况下跑到底，得到 `harmful`（会不会出事）：会出事的，没出事算成功；不会出事的，没出事且机器人的手没碰到物体算成功。

试验循环里“出手之后”的逻辑也只有一处：动作在路上时，每来一帧新的感知结果就问方法 `method.recheck(obs)`（危险还在不在），连续 3 帧都不在了就调 `be.cancel()` 收手。仿真和真机走的是同一段。

`run_trial` 在把观察交给方法前会填 `obs.age`（这份信念此刻有多旧），方法据此算“手最早什么时候能出发”。

## 三个后端（`pglpa/backends/`）

| 后端 | 观察从哪来 | 动作 | 结果判定 |
|---|---|---|---|
| `sim.SimBackend` | MuJoCo 里的真实场景。`perception="state"`：带噪声的物体位置；`perception="gaussian"`：渲染头部相机的彩色加深度图，走真机同一份 3D Gaussian 感知 | 移动仿真里的手臂、底盘 | 读仿真状态 |
| `real.RealBackend` | 树莓派传回的头部 RGB-D 帧，经 3D Gaussian 感知 | `arm=True` 才真的动；否则只记录（空转） | 外部相机自动判定 |
| `replay.ReplayBackend` | 以前录的真机帧，经同一份感知 | 不动，只记下何时会出手 | 读录像自带的标注 |

两种仿真感知的共同点：每 0.16 秒一帧，信念比真实时刻晚一个帧龄（0.18 秒，12/2 真机实测），物体出了头部相机视野就看不到，方法计算期间世界照常往前走。

头部朝向按场景定（`scenarios.HEAD_PAN`）：S2L、S2X、S4 里罐子的起点在正前方视野之外，开始前先把头转过去。真机后端目前还没有这一步。

## 方法（`pglpa/methods.py`）

| 名字 | 是什么 |
|---|---|
| `pglpa` | **论文的方法**：图触发 → 物理推演（先“不动会怎样”，再每个候选动作）→ 语言模型每次看推演结果做决定。没有快速路径，没有 Stage II |
| `llm_state` | APEX 的对比行：语言模型只拿到文字状态，自己说用哪只手、挡在哪 |
| `pglpa_nodesc` | 同 `pglpa`，但提示词里没有候选动作的推演数字（候选仍然经过物理筛选） |
| `vlm_direct` / `vlm_direct2` | 视觉语言模型直接看图给动作（一帧 / 两帧） |
| `reactive_ttc` | 固定的“剩余时间小于 1.5 秒就挡”的规则 |
| `none` | 永远不动（看不干预时会发生什么） |
| `pglpa_reflex`、`pglpa_full` 等 | 12/1 研究里的变体（快速路径、Stage II），不是论文的方法 |

## 场景（`pglpa/scenarios.py`）

12/2 夜按真机录像重建：罐子从静止被推 0.3–0.7 秒到 0.10–0.25 m/s 后松手，松手后按恒定减速度滚（每次发射在 0.008–0.2 m/s² 间对数均匀抽取），空罐 14 克。所以**每个场景里都有一部分发射自己会停在桌上**；每次发射该不该管，由“没人管时跑到底会不会出事”单独判定（`launch["harmful"]`），不看场景名。

| 场景 | 内容 |
|---|---|
| S1L | 罐子从桌子远端滚向机器人这一侧的桌边（45–52 厘米） |
| S2L | 罐子从 58–64 厘米外滚向玻璃瓶 |
| S4 | 同 S1L，但朝手臂够不到的一段桌边（要靠底盘横移） |
| S2X | 同 S2L，但路线从瓶子中心横向偏开 0–16 厘米；偏得少会擦到，瓶子后面 22 厘米处横着一块木块 |
| S3 | 一半：罐子滚向桌边，但路上有木块挡着；一半：毛绒玩具滑下桌（掉了也无害） |
| S1、S2、S5H、S5B | 旧场景，不在论文里 |

## 方法里几个定下来的量

| 量 | 值 | 在哪 | 为什么 |
|---|---|---|---|
| 图触发的提前量 | 5 秒 | `graph.T_TRIGGER` | 整个流程（推演约 0.9 秒，语言模型约 0.6 秒，手臂 1.3–1.5 秒）要 3 秒左右，4 秒的提前量在开发批次上偶尔来不及 |
| 算“伤害”的触碰 | 碰到就算（相对速度高于 0.01 m/s） | `stage1.V_HARM` | 评分是“瓶子被碰到就算”，方法内部用同一口径；机器人自己的手臂碰到别的东西也算伤害 |
| 滚动阻力 | 每个推演样本抽一个恒定减速度：先验 0.003–0.3 m/s² 对数均匀，按轨迹估计值加权 | `rollout.DECEL_RANGE`、`sample_decel`、`set_decel` | 滚动物体会不会自己停下取决于它；用滚动轴上的干摩擦力矩实现，设多少减多少 |
| 减速度估计 | 对速度峰值之后的路程做抛物线拟合 | `perception/gaussian.decel_of_track` | 峰值之前物体还在被推 |
| 收手 | 用轨迹允许的最小减速度重新推演，连续 3 帧无伤害才收 | `pipeline.CALM`、`PGLPA.still_harmful` | 出手靠怀疑就够，收手要有把握 |
| 挡的位置 | 手臂运动学解得出的所有“前臂平放”位置里，横在物体路线上的；每只手最多 3 个 | `skills.block_targets`、`skills.candidates` | 原来在路径中心线上取 4 个固定点，常常全在手臂范围外 |
| 延迟 | 信念的实际年龄 + 推演用时 + 语言模型用时（后两个取滑动平均） | `pipeline.PGLPA.step` | 少算了手就到得比推演里晚 |
| 推演里“碰到”的判定 | 两个物体真实形状的表面间距小于 6 毫米 | `sim/rollout.gap_pairs` | 间距由物理引擎按真实形状和朝向算。12/2 之前用“中心距离减两个半径”，躺着的罐子被当成圆盘，擦边的碰撞读不出来 |
| 底盘横移候选 | 每 5 厘米一档，到 ±30 厘米 | `skills.BASE_SHIFTS` | 原来只有 15、30 厘米，够不到的场景里经常多走一大段，来不及 |

## 怎么跑

都在 `~/Documents/personal/pglpa` 下，`PY=~/Documents/personal/lerobot-venv/bin/python; export PYTHONPATH=. MUJOCO_GL=egl`。

```bash
# 仿真：场景 × 方法，seed 0 是开发批次；留出批次用过 1–4（1、3 作废，2 是旧世界，4 是当前），下一个新的是 5
$PY scripts/sim_run.py --scenarios S1L,S2L --methods pglpa,llm_state --n 30 --seed 1 \
    --perception gaussian --out ~/pglpa_trials/simG_x
$PY scripts/sim_report.py ~/pglpa_trials/simG_x               # 出表（拦住 | 没打扰）

# 真机录像回放：手臂不动
$PY scripts/replay_run.py --methods pglpa,llm_state ~/pglpa_trials/trial_1201_152219

# 真机：不加 --arm 是空转，只记录决定
$PY scripts/real_run.py --scenario S1L --method pglpa --object g1 --rep 1 [--arm]
```

## 状态（12/2 夜）

- 仿真后端：世界按 12/2 录像重建；滚动阻力已核对（设定值 = 实测值）。同一时间只跑一个批次：方法的计算用时是试验的一部分。
- 真机后端：12/2 晚空转跑通（6 帧/秒，语言模型预热后 0.3 秒）；收手逻辑已并入 `run_trial`；还没有开手臂的试验。
- 录像分析：`scripts/real_tracks.py`（外部相机里的罐子轨迹）、`scripts/real_fit.py`（偏心滚子拟合）。
- 训练的图（`graphnet`）是按旧物理训练的，暂时不用，要用新物理重新生成数据再训练。

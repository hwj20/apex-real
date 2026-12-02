# PGLPA 项目接口（12/2）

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
| `finish(scenario, acted)` | 把试验跑完并判定结果：`{"outcome": {...}, "success": ...}` |

成功的判定只有一处：`api.success(scenario, outcome, acted)`。

## 三个后端（`pglpa/backends/`）

| 后端 | 观察从哪来 | 动作 | 结果判定 |
|---|---|---|---|
| `sim.SimBackend` | MuJoCo 里的真实场景。`perception="state"`：带噪声的物体位置；`perception="gaussian"`：渲染头部相机的彩色加深度图，走真机同一份 3D Gaussian 感知 | 移动仿真里的手臂、底盘 | 读仿真状态 |
| `real.RealBackend` | 树莓派传回的头部 RGB-D 帧，经 3D Gaussian 感知 | `arm=True` 才真的动；否则只记录（空转） | 外部相机自动判定 |
| `replay.ReplayBackend` | 以前录的真机帧，经同一份感知 | 不动，只记下何时会出手 | 读录像自带的标注 |

两种仿真感知的共同点：信念都比真实时刻晚一个帧龄（0.25 秒），物体出了头部相机视野就看不到，方法计算期间世界照常往前走。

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

| 场景 | 内容 | 正确做法 |
|---|---|---|
| S1L | 罐子滚向桌边，4–6 秒 | 挡住 |
| S2L | 罐子从 58–64 厘米外滚向玻璃瓶，0.12–0.145 m/s，3.4–4.6 秒 | 挡住 |
| S4 | 罐子滚向手臂够不到的桌边，4–6 秒 | 底盘横移加挡 |
| S3 | 一半：罐子沿桌面滚过；一半：毛绒玩具滑下桌 | 不动 |
| S2X | “擦肩而过”：同 S2L，但罐子的路线从瓶子中心横向偏开 0–16 厘米（随机）。偏得少会撞上，偏得多擦不到；每次发射的对错由“没人管时会不会碰到瓶子”单独判定（`launch["harmful"]`） | 会撞就挡，不会撞就不动 |
| S1、S2 | 12/1 的快速档（1.5–3.5 秒），对“每次都问语言模型”的流程来说太快 | 挡住 |
| S5H、S5B | 探索性：罐子撞罐子。语言模型给的质量范围分不出满罐和空罐，暂不用 | — |

## 方法里几个定下来的量

| 量 | 值 | 在哪 | 为什么 |
|---|---|---|---|
| 图触发的提前量 | 5 秒 | `graph.T_TRIGGER` | 整个流程（推演约 0.9 秒，语言模型约 0.6 秒，手臂 1.3–1.5 秒）要 3 秒左右，4 秒的提前量在开发批次上偶尔来不及 |
| 算“伤害”的碰撞速度 | 高于 0.10 m/s | `stage1.V_HARM` | 更慢的触碰不算伤害 |
| 推演里“碰到”的判定 | 两个物体真实形状的表面间距小于 6 毫米 | `sim/rollout.gap_pairs` | 间距由物理引擎按真实形状和朝向算。12/2 之前用“中心距离减两个半径”，躺着的罐子被当成圆盘，擦边的碰撞读不出来 |
| 底盘横移候选 | 每 5 厘米一档，到 ±30 厘米 | `skills.BASE_SHIFTS` | 原来只有 15、30 厘米，够不到的场景里经常多走一大段，来不及 |

## 怎么跑

都在 `~/Documents/personal/pglpa` 下，`PY=~/Documents/personal/lerobot-venv/bin/python; export PYTHONPATH=. MUJOCO_GL=egl`。

```bash
# 仿真：场景 × 方法，seed 0 是开发批次，seed 1、2 是留出批次
$PY scripts/sim_run.py --scenarios S1L,S2L --methods pglpa,llm_state --n 30 --seed 1 \
    --perception gaussian --out ~/pglpa_trials/simG_x
python3 scripts/sim_tables.py ~/pglpa_trials/simG_x          # 出表

# 真机录像回放：手臂不动
$PY scripts/replay_run.py --methods pglpa,llm_state ~/pglpa_trials/trial_1201_152219

# 真机：不加 --arm 是空转，只记录决定
$PY scripts/real_run.py --scenario S1L --method pglpa --object g1 --rep 1 [--arm]
```

## 状态

- 仿真后端：已验证，和 12/1 的结果对得上（同一批试验成功数一致）。
- 录像回放：已在 12/1 的两段真机录像上跑通。
- 真机后端：代码写好，**还没在真机上跑过**（12/2 机器人不在线）。第一次要先空转确认取图和感知，再开手臂。真机上转头对准场景（S2L、S2X、S4）也还没做。

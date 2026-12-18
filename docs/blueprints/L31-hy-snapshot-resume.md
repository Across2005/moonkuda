# L31 — hy_v3（hy-mt3 30B）运行态快照/续跑（第二主流模型适配）

> 日期：2026-12-17
> 上游：L28（GPU+SSD 架构）、L29（块层/热池）、L30（通用快照协议 + qwen35 0.8B 续跑）
> 方法：`moonbit-engine-dev` skill — spec → tracer ticket → 判据先于实现 → 分层验证。

## 0. Problem Statement

L30 已交付模型无关快照协议并在 qwen35 0.8B 上验证「prefill 落盘 → 新状态恢复 →
贪心续跑逐位一致」。下一步要证明协议不是 qwen 特化：把第二主流模型 hy_v3
（hy-mt3 30B MoE，48 层）接入同一协议，完成端到端运行态快照/恢复续跑。

## 1. Solution

- 复用 L30 协议与块层，不新增文件格式、不改量化层、不改 hy 前向数值路径。
- hy_v3 适配器：`hy_state_segments_current(f)` 导出：
  - 每层 K 缓存（`kvk.<li>`）、V 缓存（`kvv.<li>`）原始设备字节，共 96 段；
  - 当前 hidden 状态（`hidden`）位于 `f.hA`（48 层偶数，层循环结果回到 hA）。
- 控制状态：hy 前向的位置 `pos` 由调用方逐步传入（无持久计数器），无 SSM 环形指针；
  快照头 `pos` 记录下一个待喂 token 位置，`ring_pos` 为空数组。
- 端到端判据：prompt `[9419,2000]`（pos0/1）后保存快照；原会话采样/续跑得到
  `[120029,120030]`（既有 P2-7 G 锚）；释放原上下文后重新构建全新 hy 上下文，
  restore 同一快照，续跑必须得到 `[120029,120030]` 逐位一致。

## 2. Implementation Decisions

- `kv_snapshot.mbt` 增加 `hy_state_segments_current(f)`：内部复用
  `hy_state_segments(f, f.hA)`，调用方无需直接触碰 HyForward 私有字段。
- 指纹：`snapshot_fingerprint(HY_MT3_GGUF, "hy_v3", nkv*hd, kv_cap, 48)`，
  即模型路径 + 架构 + 单层 KV 维 + kv_cap + 层数；错指纹在写设备前拒绝。
- 测试构建参数沿用 P2-7 G：`hy_forward_build(m, path, 48, kv_cap=8, 512 MiB staging, stream)`。
- 内存纪律：原上下文与新上下文不能同时驻留（Tier0+动态 Tier1 池在 8 GB 卡上）；
  先 free 原上下文再 build 新上下文；恢复目标是全新零初始化上下文。
- 快照规模（kv_cap=8）：48 层 × 2 × 4×8×128×4 B = 1,572,864 B + hidden 8,192 B
  = 1,581,056 B（约 1.58 MB），验证协议在第二个模型上的字节形状/性能。

## 3. Testing Decisions（判据）

### H3 hy_v3 端到端续跑
- `hy_gguf_present()` 为假或无 GPU 时 SKIP（与既有 hy 测试一致）。
- 新上下文构建后 KV/hA 为零；错指纹 restore 必须 Err 且 hA 仍为零（抽查首元素）。
- 正确指纹 restore 后：
  - `snapshot_header` 校验 pos=2、segment_count=97、首段名 `kvk.0`、末段名 `hidden`；
  - 恢复会话采样第 1 个 token = 120029；喂入 pos2 后采样第 2 个 = 120030；
  - 与原会话结果逐 token 一致（同时断言原会话 = `[120029,120030]`）。
- 记录 `segments/snap_bytes/save_ms/restore_ms` 到输出与证据。
- 结束清理：两次 `hy_forward_free`、`stream_destroy`、`snapshot_delete`；无 `_l31*` 残留。

### 门禁
```
moon check --target native --deny-warn
moon test --target native            # 全套件 136 + 新增 1 = 137
moon build --target native
```
原有 136 项及全锚（P1-7d/E/G/H/L22T/L30 S2 等）不得回归。

## 4. Tracer tickets
### T1: adapter 公开入口（Blocked by: None）
- [ ] `hy_state_segments_current(f)`；不改协议/块层。
### T2: H3 端到端测试（Blocked by: T1）
- [ ] 原会话 [120029,120030]；全新上下文恢复后 [120029,120030]；错指纹拒绝；
      97 段/头字段/清理断言全过。
### T3: 全套件 + 证据 + 蓝图回填（Blocked by: T1–T2）
- [ ] 137/137、check/build exit 0；`docs/evidence/l31-hy-snapshot-2026-12-17.log`；
      更新 L30/L31 状态。

## 5. Out of Scope / 后续
- 不做 paged KV/4KiB 页注意力改造、异步快照流水线、快照压缩/增量。
- 不改 hy 生成 API 为显式 session 对象（本片用 `hy_forward_step_dev` +
  `hy_sample_dev` 组合验证续跑）。
- 不验证 hy-mt3 长上下文 kv_cap 大值（本片 kv_cap=8 对齐 P2-7 G 锚）。

## 6. 回滚与风险
- 仅新增一个公开 wrapper 与一个测试文件；回滚只移除新增内容，不影响现有 136 项。
- 两次构建 hy 上下文增加测试耗时与显存峰值；原上下文先释放，沿用现有测试的
  free/build 顺序。

## 7. 验证结果（2026-12-17，证据 docs/evidence/l31-hy-snapshot-2026-12-17.log）
- [x] T1 `hy_state_segments_current(f)` 公开入口，复用 L30 协议/块层，无格式变更。
- [x] T2 H3 PASS：真实 hy-mt3 权重，prompt [9419,2000]，97 段/1,593,344 B；
      原会话与恢复会话均得 [120029,120030] 逐位一致；错指纹 Err 且 hA 保持 0；
      save_ms=47 / restore_ms=31。
- [x] T3 全套件 137/137 PASS；check --deny-warn exit 0；build exit 0；
      工作区与 F: 无 `_l31*` 残留；既有锚全部保持。

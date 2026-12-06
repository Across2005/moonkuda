# MoonKUDA 设计：用 MoonBit 实现的 CUDA 兼容计算层

## 1. 目标与边界

用 MoonBit 从零实现一个 KUDA 风格的 CUDA Driver API 兼容层（前缀 `ku*`），
使**管理层完全由 MoonBit 掌控**：句柄存活判定、对象生命周期、参数窗口打包、
发射校验、错误映射、后端分发。C stub 只做 nvcuda.dll 的 ABI 原子适配，
不含任何管理逻辑。

### 1.1 为什么不是 EwokOS 的 KUDA

EwokOS KUDA（`E:/A3.8/ewokos/projects/kuda`）开源了 Driver API 兼容层与
一套 LLM 算子源码，但其硬件后端仅 Adreno 690 / GA10B（sm_87），使用
`nvkuda::wmma`、`IMMA.16864.u4.s4` 等平台专有指令，且无 Windows 后端。
在本项目机器（RTX 5060 Laptop / sm_120 / Windows）上无法发射 kernel。

MoonKUDA 保留 KUDA 的**架构思想**（源码级 API 兼容 + 核心/BSP 分层 +
CPU sim 兜底），但重新落地后端：

- GPU 后端：nvcuda.dll 的 CUDA Driver API + **PTX JIT**
  （`cuModuleLoadDataEx` 直接编译 PTX 文本，无需 nvcc、无需 cubin）。
  实测 `.version 8.0 / .target sm_90` 的 PTX 可在 sm_120 上 JIT 并执行
  （证据 `docs/evidence/moonkuda/ptx-jit-probe.md`）。
- CPU 后端：MoonBit 实现的标量算子，无 GPU 时照常运行（对齐 KUDA 的
  backend_sim 契约）。

### 1.2 明确不做的部分

- 不重写 CUDA 本体（nvcc/PTX JIT 编译器/driver 仍是 NVIDIA 闭源）——那是
  硬件层，不是兼容层。
- 不承诺 NVIDIA 二进制兼容（与 KUDA 一致，只做定义清晰子集的源码兼容）。
- 不实现 PTX JIT 本身——由 nvcuda.dll 承担。

## 2. 分层架构

```
┌─────────────────────────────────────────────────────────┐
│ L4  应用 / harness                                       │
│      LLM 算子（MoonBit 调用的 PTX kernel + CPU 孪生体）    │
├─────────────────────────────────────────────────────────┤
│ L3  MoonKUDA 核心（MoonBit，本项目重写）                   │
│      moonkuda/api.mbt       ku* API 面 + 生命周期          │
│      moonkuda/table.mbt     句柄表 + 存活判定              │
│      moonkuda/launch.mbt    参数窗口打包 + 发射校验         │
│      moonkuda/error.mbt     CUresult → kuResult 映射        │
│      moonkuda/backend.mbt   后端虚表分发（GPU / CPU sim）   │
├─────────────────────────────────────────────────────────┤
│ L2  C stub（moonkuda/ffi/moonkuda_stub.c）               │
│      仅原子 ABI 适配：u64 句柄透传、PTX 字节缓冲、          │
│      kernel 参数 u64 数组、cuGetErrorString 解码            │
├──────────────┬──────────────────────────────────────────┤
│ L1a GPU 后端 │ L1b CPU sim 后端                          │
│  nvcuda.dll  │  MoonBit 标量算子（无 GPU 兜底）            │
│  PTX JIT     │                                           │
└──────────────┴──────────────────────────────────────────┘
```

依赖方向自上而下。L3 是本项目实质产出的"引擎核心"，L2 是薄适配层。

## 3. API 面（M0 子集，源码级兼容）

对齐 EwokOS KUDA 的 M0 承诺（`kuda.h`），前缀 `ku*`：

| 领域 | API | MoonBit 实现职责 |
|---|---|---|
| 初始化/设备 | `ku_init`、`ku_device_get_count`、`ku_device_get`、`ku_device_compute_capability` | 状态机 + 设备表 |
| 上下文 | `ku_ctx_create`、`ku_ctx_destroy`、`ku_ctx_sync`、`ku_ctx_set_current` | 生命周期 + 级联销毁 |
| 模块 | `ku_module_load_ptx`、`ku_module_unload`、`ku_module_get_function` | PTX 缓冲管理 + 函数表 |
| 显存 | `ku_mem_alloc`、`ku_mem_free`、`ku_memcpy_h2d`、`ku_memcpy_d2h`、`ku_memset` | 分配表 + 范围校验 |
| 发射 | `ku_launch_kernel` | 参数窗口打包 + grid/block 校验 |
| 流/事件 | `ku_stream_create`、`ku_stream_sync`、`ku_event_*` | 对象表 + 计时 |
| 错误 | `ku_get_error_string`、`ku_get_error_name` | CUresult 映射 |

刻意不实现：PTX JIT 本身、texture/surface、图形互操作、UVM、CUDA graph。

## 4. 关键设计决策

### 4.1 句柄用 u64 透传，不用指针算术

MoonBit 不直接持有 C 指针。C stub 把 `CUdevice/CUcontext/CUmodule/CUfunction/
CUdeviceptr/CUstream/CUevent` 统一以 `uint64_t` 值透传；MoonBit 侧用
`@moonkuda.table` 的对象表记录类型与状态，实现 KUDA 式的"句柄存活判定
不解引用句柄本身"（陈旧句柄被对象表拒绝，而非触碰已释放内存）。

### 4.2 PTX 作为 kernel 载体，绕开 nvcc

`ku_module_load_ptx(ptx : String)` 把 PTX 文本经 C stub 送入
`cuModuleLoadDataEx`。JIT 约束（实测）：
- `.version 8.0` + `.target sm_90` → sm_120 上 JIT 成功并向下兼容；
- `.target sm_120` 在 PTX 8.0 下被 ptxas 拒绝（需 PTX 9.0+）。
- PTX 语法注意：寄存器需显式声明（含参数加载目标）；`add.u64` 两侧须同型
  （u32 偏移先 `cvt.u64.u32`）；特殊寄存器名勿与本地寄存器冲突。

### 4.3 参数窗口打包在 MoonBit

`ku_launch_kernel` 接收类型化参数描述（u64 / u32 / f32 及其数组），
由 MoonBit 打包成连续的 64-bit 窗口，再交给 C stub 的一次原子调用。
这与 KUDA `launch.c` 的 `pack_params` 对齐，是管理层逻辑，必须在 MoonBit。

### 4.4 后端虚表：GPU 优先，CPU sim 兜底

`backend.mbt` 定义后端接口。`ku_init` 时若 nvcuda.dll 不可用或
`cuInit` 返回 no-device，自动切到 CPU sim 后端——同一份 MoonBit 应用
代码无需改动。这是 KUDA"CPU 是参照"契约的延续。

## 5. 与现有工程的关系

- 独立于 `tir-moon/ffi`（那是 tir.dll 推理引擎 FFI）与 `tir-moon/engine`
  （那是 llama.dll 细粒度引擎封装）。MoonKUDA 是新的 `moonkuda/` 包。
- 不与 `tir_openai_server.py` 冲突；它是更底层的计算层，未来可作为
  推理算子后端，也可独立作为通用 GPU 计算 API 使用。

## 6. 验收标准

1. MoonBit 管理层单测通过（句柄生命周期、参数打包、错误映射）。
2. 端到端：MoonBit 代码经 MoonKUDA 在 RTX 5060 上发射 PTX kernel，
   vec_add 1024 元素与 CPU 参照逐元素一致。
3. CPU sim 后端在禁用 GPU 时给出相同结果。
4. C stub 编译通过、MoonBit native 构建通过。

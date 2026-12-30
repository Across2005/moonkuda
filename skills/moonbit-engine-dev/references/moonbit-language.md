# MoonBit 编程注意事项（语言层）

> 来源：MoonBit 官方 nightly 文档（https://docs.moonbitlang.com/en/latest/）。写 MoonBit 代码前先读本文对应小节，别凭别的语言的习惯猜。

## 一、数值类型

- Int 与 UInt 仍是 Int32 / UInt32 的别名，但 formatter 一律输出显式宽度名 Int32 / UInt32。
- 字面量默认 Int32；无符号加 U 后缀，64 位加 L 后缀（UInt64 用 UL）。
- 浮点字面量默认 Double；写 Float 必须带类型标注（let f : Float = 3.14）。
- 浮点遵循 IEEE：-0.0 == 0.0，NaN 与任何值都不相等（含自身）；含 NaN 的排序 / 哈希用 Float::total_compare / Double::total_compare，NaN 不要当哈希键。
- 整数溢出静默回绕：Int32 最大值 +1 得 -2147483648。要宽位计算，**先转再算**（x.to_int64() + 1），转完再算就来不及了。
- 数值字面量可含下划线（1_000_000），支持 0b / 0o / 0x 前缀。

## 二、String 与字节容器

- **String 是 UTF-16 code unit 序列**，不是 UTF-8 字节序列；code_unit_at 返回 UInt16。
- 多行字符串：#| 保留原文，$| 做转义与插值；同一块里不要混用两种前缀。
- 插值 {expr} 要求该类型实现 Show trait；插值表达式内不能出现换行、{} 或引号。
- 字节容器分四类：Bytes（拥有、不可变）、BytesView（借用、不可变）、Array[Byte]（拥有、可变）、ArrayView/MutArrayView（借用）。
- Byte 字面量 b'a'，Bytes 字面量 b"..."；Bytes 支持插值（按 UTF-8 编码）。

**引擎实战含义**：MoonKUDA 的 tokenizer 曾按 token 逐段解码导致跨 token 多字节 UTF-8 被截断；现已统一为先维护**字节缓冲区**（拼接各 token 的原始字节），最后统一 UTF-8 解码，并有两套 tokenizer 的跨 token 多字节回归测试。不要用 String 直接当字节容器；需要处理代理对时显式按 UTF-16 code unit 组合/拆分，或在字节层完成编解码。

## 三、错误处理

- 定义具体错误类型用 suberror：suberror E1 { E1(Int32) }，可多个构造子、可标注字段（x~ : String）。
- 所有错误可提升为通用 Error 类型；匹配 Error 时必须留通配 _ 兜底。
- 匹配某个具体 suberror 的全部构造子用 Type::_；可用 as 捕获具体值。#non_exhaustive 的 suberror 在 Error 上匹配时用 Type::_，不要用 Type::..。
- 函数签名用 raise 标注可能抛错：fn f() -> Unit raise E1；省略即 raise Error。
- 不抛错的函数标 noraise，让调用方少一层 try。
- 错误多态：形参用 raise? 表示「可能抛也可能不抛」，签名由实际传入的函数决定。
- 捕获：try ... catch { E1(s) => ... } noraise { v => ... }；单表达式时 try 与大括号都可省。
- 把错误变成值：let res = ... catch { e => Err(e) }，得到 Result[T, E]。
- 意外错误直接 panic：try! expr。
- 内置 Failure 类型与 fail(msg) 构造器；实践里优先用 fail 而不是手工构造 Failure。
- 一个 try 块里混抛多种错误时，公共错误类型退化为 Error，catch 必须带 _ 与 e => raise e 兜底。

**引擎实战含义**：MoonKUDA 的错误类型集中在 error.mbt；对外 API 失败时优先返回具名 suberror，而不是 fail（fail 会带源码位置，适合断言与崩溃路径）。

## 四、可见性与 trait

- 默认一切顶层定义对其他包**不可见**；顶层 fn / let / const 加 pub 才导出。
- 类型可见性四档：priv（完全不可见）、默认 abstract（只见名不见构造）、pub（readonly：外部可读可解构，不可构造不可改）、pub(all)（完全公开）。
- trait 四档：priv、默认 abstract（sealed）、pub（readonly，方法可外部调用但仅本包可新增实现）、pub(open)（完全开放）。
- **pub 不能建立在 priv 之上**：pub 字段用 priv 类型、pub 函数用 priv 参数或返回类型，都是编译错误。
- trait 实现唯一性由编译器保证：一个 Type: Trait 组合全局只有一个实现，别在别处再实现同一组合。
- 用 extend 把 trait 方法挂到类型的“方法式 API”上：pub extend T with Debug::{to_repr}。

**引擎实战含义**：#derive 只生成 trait 实现，**不会自动把方法挂成点语法**；要用 Debug::to_repr(t) 或 t.to_repr()，就得补一条 extend 声明。MoonKUDA 的 console 包正是靠独立 library 包 + pub 接口隔离可见性。

## 五、派生与属性

- #derive(...) 放在类型定义前，可派生 Eq、Compare、Debug、Default、Hash、Arbitrary、Shrink、ToJson 等；每个字段都要满足该 trait 的要求。
- 派生 Enum 的 Default 时，必须**恰好有一个无参构造子**，否则报 “cannot find a constant constructor as default”。
- 派生实现后若要走方法式 API，配一条 extend 声明。
- 其他内置属性：#deprecated（可带消息、skip_current_package）、#alert(类别, 消息)、#alias(旧名, deprecated)（平滑改名）、#export_name("符号名")（导出符号，native 后端要求合法 C 标识符）、#callsite(autofill(loc))、#non_exhaustive。
- 自定义属性用 custom. 命名空间，编译器忽略，供外部工具解析。
- MoonBit **不支持运行时反射**；需要动态行为就用编译期代码生成，不要为“灵活”引入反射。
- 旧式尾部 derive(...) 语法由 moon fmt 迁移。

## 六、包、模块与导入

- 包 = 若干源文件 + 一个 moon.pkg；模块 = 多个包 + 一个 moon.mod。包名由**目录名**决定，不可配置。
- moon.pkg 关键声明：import { ... }、pkgtype(kind: "library" | "executable" | "foreign_library")、options(...)、以及顶层赋值（proof_enabled = true 这类）。
- **普通 core 包必须显式 import**（如 moonbitlang/core/json、moonbitlang/core/test），否则报 E4037；prelude 是唯一例外，默认可用。
- 默认别名是标识符最后一段；可用 @c 自定义别名；pub using 可再导出。
- internal 包（如 a/b/c/internal/x）只对 a/b/c 及其子包可见。
- 条件编译：#cfg(target = "native") 选 import；options(targets: {...}) 按后端 / 优化级别（wasm / wasm-gc / js / debug / release）筛文件，支持 and / or / not 嵌套。
- experimental = true 标记实验包，消费方需 options("allow-experimental-packages": true)。
- 旧格式 moon.mod.json / moon.pkg.json 已不被普通命令接受，先跑 moon fmt 迁移。

**引擎实战含义**：MoonKUDA 的 src/console 是 library 包（pkgtype(kind: "library")，注意不是 "lib"），src/moon.pkg 里 import "across2005/moonkuda/src/console" @console；ffi 是 stub 包，用 options("native-stub": [...]) 绑 C 文件。

## 七、FFI 与 C 后端

- 声明外部函数：extern "C" fn put_char(ch : UInt32) -> Unit = "function_name"；也可用 extern "wasm" / extern "js"。
- 类型映射：FixedArray[T] ↔ C 数组（JS 侧为 Array，FixedArray[Byte] 为 Uint8Array）；Ref[T] ↔ T*（Ref[Int32] 即 int32_t*）；返回 Unit ↔ void。
- C stub：在 moon.pkg 里 options("native-stub": ["foo.c"])，C 侧建议 #include "moonbit.h"（在 ~/.moon/include，含类型定义与工具宏）。
- 链接外部库：options("link": { "native": { "cc-link-flags": "-l<lib>" } })。
- **native 后端产出的是静态库（.a / Windows .lib），不是 dll / so**。要动态加载（如 MoonKUDA 自己 LoadLibrary nvcuda.dll），必须自己写 stub 做 dlopen / LoadLibrary + GetProcAddress，不能指望 cc-link-flags。
- 导出符号用 #export_name("attr_add")，包内唯一；不能用于泛型函数或带可选参数的函数。

## 八、测试

- 行内测试块：test "名字" { ... }；名字可选，以 "panic" 开头表示该测试**期望触发 panic**，不 panic 反而算失败。
- **moon test 的当前工作目录是模块根**，不是包目录，也不是测试文件所在目录；相对路径一律按模块根解析。
- 快照测试三类：debug_inspect(x, content="...")（Debug）、json_inspect(x, content=...)（ToJson）、@test.T::write/writeln + t.snapshot(filename="...")（任意输出，落盘到包的 __snapshot__ 目录）。
- moon test --update 自动补全 / 更新快照内容。
- 属性测试：用 core 的 quickcheck，@quickcheck.check(prop, count=100, seed=2026)；属性类型要实现 Arbitrary / Shrink / Debug；反例要留成普通回归测试，并保持 seed 与工具链版本一致。
- quickcheck 依赖需在 moon.pkg 里 import { "moonbitlang/core/quickcheck" } for "test"。
- 黑盒测试与白盒测试按文件位置区分（_test.mbt 与包内测试）；moon test -p 包名 -f 文件名 -i 索引 可只跑一个；--doc 跑文档测试。

## 九、工具链命令与关键选项

| 命令 | 用途 | 常用选项 |
| --- | --- | --- |
| moon new <PATH> | 新建模块 | |
| moon check | 只做类型检查（不产目标文件） | --target、--deny-warn、--output-json、--explain、-p/--package-path、--no-mbti、-w/--watch |
| moon build | 构建 | --release、-g/--debug、--target、--deny-warn、-j/--jobs、--enable-coverage |
| moon test | 跑测试 | -p/--package、-f/--file、-i/--index、--doc、--update、--build-only、--no-parallelize、--test-failure-json |
| moon run <包或文件> | 运行 | --build-only、--target |
| moon info | 生成各包的 .mbti 接口文件 | |
| moon fmt | 格式化 / 迁移旧清单格式 | --check |
| moon doc [SYMBOL] | 生成或搜索文档 | --serve、-b/--bind |
| moon bench | 跑基准 | |
| moon clean | 删 _build | |
| moon add / remove / install / tree / update / publish / package | 依赖与发布 | |
| moon coverage | 覆盖率 | |
| moon upgrade / version / shell-completion / login / register | 工具链与账号 | |
| moonx <script> | 直接跑脚本与已发布工具，无需预装 | |

- **--target 取值**：wasm、wasm-gc、js、native、llvm、all。MoonKUDA 用 native。
- **--deny-warn 把警告当错误**：CI 里用它卡住 deprecated 累积（MoonKUDA 当前 `--deny-warn` 检查为 0 error / 0 compiler warning，仅余 moon 包的既有 blackbox-test 提示；历史 142 个 deprecated 警告是旧基线，不要写死在文档里）。
- moon check 会顺带更新 pkg.generated.mbti；不想更新加 --no-mbti。
- moon info 生成 .mbti，跨包改接口时用它刷新声明。
- moon fmt --check 可当 CI 格式门禁。
- **文档是 nightly，本地工具链可能更旧**：用命令前先 `moon version` 记版本，再 `moon <子命令> --help` 核对选项是否真的存在；官方文档写了的选项，本地未必有。本机核对过存在的：--deny-warn、--output-json、--explain、--no-mbti（check），--no-parallelize、--test-failure-json、-p/-f/-i、--doc-index、--update（test），以及 moon info / bench / coverage / upgrade / shell-completion / moonx。

## 十、引擎实战速查（MoonKUDA）

- 产物路径 = _build/native/debug/build/<包目录名>/<包目录名>.exe；moon.pkg 在 src/ 时是 build/src/src.exe。
- 构建前先停服务：exe 被占用时 moon build 会报看似无关的失败。
- 服务用 0.0.0.0 监听时暴露面扩大，是有意选择才这么做。
- nvcuda.dll 的 PTX JIT 是**运行时动态加载**，MoonBit 侧只能走 extern "C" + 自建 stub。
- 历史 142 个 deprecated 警告（主要是 Char::from_int 应改 Int::unsafe_to_char / Int::to_char）已在后续清理中收敛；新增代码仍不要引入同类弃用调用。
- 本机工具链实测版本：moon 0.1.20261104（2026-11-04），moonc v0.10.20（2026-11-05），已启用 rr_moon_mod / rr_moon_pkg 特性开关（新 moon.mod / moon.pkg 格式可用）。
- console 子包必须参与 check / test / build；它是 library 包不是 exe 包。

## 十一、字符串下标与字符转换（实战踩坑）

- `s[i]` 取到的是 **UTF-16 码元（UInt16）**，不是 Char。
  - 直接 `s[i].to_string()` 得到的是数字（`"E"` 变成 `"69"`），不是字符。
  - 取字符：`Char::from_int(s[i].to_int()).to_string()`，或 `s.code_unit_at(i).to_char()`。
  - 比较字符用码点：`s[i].to_int() == 47`（`/`）、`== 92`（`\`）、`== 59`（`;`）。
- 真实事故：路径分隔符拆分用 `c.to_string()` 拼接，把 `"E:/model"` 变成 `"695847109111100101108"`，目录遍历全部返回 rc=-2，而代码里静默 `return`，扫描结果为 0 却不报错。
- 两条纪律：
  1. 字符串转字节数组（喂给 C ABI）一律显式走码点转换，不用下标直接取。
  2. 目录打开 / 文件读取失败必须留下日志或计数，**静默失败会把 bug 伪装成「没有模型」**。
- 字符串字面量里含 `|` 时不要用 `|#` 包裹多行字符串（那会提前结束）；含 `#|` 同理。


## 十二、近期项目实战补充（2026-12）

- **Float 局部变量默认推断为 Double**：`let mut whole = 0.0` 后再与 Float 运算会报 `Expr Type Mismatch (Float vs Double)`；即使所在函数返回 Float，局部量仍需显式标注：`let mut whole : Float = 0.0`、`let d : Float = Float::from_int(c - 48)`。
- **String 方法差异**：当前工具链 `String` 没有 `.to_lowercase()`；`split(...)` 返回 `Iter`，需要下标先 `.collect()`；切片（`s[a:b]`、`find` 后的切片）是 `StringView`，要赋给 String 变量或拼接前必须 `.to_owned()`；拼接优先用插值 `"\{expr}"`。
- **StringBuilder** 是内部可变对象：`let sb = StringBuilder()` 即可，加 `mut` 会触发 `unused_mut`（配合 `--deny-warn` 会失败）。
- **fs 函数是 async**：mbtx 里 `@fs.readdir/@fs.read_text/@fs.kind` 等需要 `async fn` 调用；在普通 `fn` 闭包/helper 里调用会报 E4149，helper 也要标 `async fn`。
- **测试运行器**：`moon test --outline` 列出测试；`moon test path1 path2 ...` 可只跑选定文件；`-f/--filter` 是 glob（`"P2-5 D-2*"`），裸子串会 no test entry found；`--no-parallelize` 在 GPU 测试避免并行争抢显存。直接运行 `*_test.exe` 可能因缺 harness 环境 panic，优先用 `moon test`。
- **PowerShell 中文输出**：MoonBit `@process.run` 读 PowerShell 输出前在命令里加 `[Console]::OutputEncoding=[System.Text.Encoding]::UTF8`，否则中文 Windows 输出可能触发 `moonbitlang/core/encoding/utf8.Malformed.Malformed`。
- **崩溃检查点**：管道下 `println` 是块缓冲、崩溃会丢尾部；用 `eprintln`（stderr 无缓冲）+ 唯一前缀，排查完 grep 清除。
- **Windows 崩溃事件日志**：`Get-WinEvent -FilterHashtable @{LogName='Application'; Id=1000} -MaxEvents N` 获取 faulting module/offset；同 offset 多次出现是确定性路径线索。
- **MoonBit 原生审查命令**：`moon check --target native --deny-warn`、`moon check --fmt`（检查格式，输出 File not formatted）、`moon ide analyze [pkg] --target native`（公共 API 依赖方 usage 计数，`usage: 0` 仅作 dead API 线索，同包调用不计）、`moon ide outline <path>`、`moon ide workspace-symbols`、`moon ide peek-def/find-references --loc path:line:col`、`moon test --outline`、`moon info`、`moon prove`（Why3 证明）。
## 十三、2026-12 全引擎加固补充

- **乘法溢出先于类型转换**：`((stride * max_tokens * 4).to_int64())` 会先在 Int32 里乘完再转，可能已回绕；先转再乘：`stride.to_int64() * max_tokens.to_int64() * 4L`。定长数组大小来自不可信字段时先判 `n < 0 || n > limit`。
- **边界判断用减法**：`p >= 0 && n >= 0 && p <= b.length() && n <= b.length() - p` 比 `p + n <= b.length()` 安全（后者可被 `p+n` 溢出绕过）；所有二进制解析器统一此写法。
- **位运算与比较优先级**：`b1 & 0xC0 == 0x80` 会按 `b1 & (0xC0 == 0x80)` 解析并类型报错；位运算与比较/逻辑混用一律加括号：`(b1 & 0xC0) == 0x80`。
- **闭包捕获与追踪模式**：闭包按引用捕获数组与 `mut` 局部（`let owned : Array[UInt64] = []` 可在 alloc 闭包里 `push`，失败时遍历 `owned` 释放）；可用局部遮蔽包级函数做追踪包装（`let base = m5_alloc_zero; let m5_alloc_zero = fn(n, s) { ... }`）避免逐行改大批调用点，但只在短作用域使用。
- **表达式语法坑**：`"x" + if cond { ... } else { ... }` 解析失败，需加括号或优先用插值 `"x\{if cond { ... } else { ... }}"`；`@fs.kind` 等不能写成 `match expr { ... } catch { ... }`，按 `let x = expr catch { ... }` 或在已标注 raise 的 helper 中使用 match。
- **字符串/视图**：`split("\n")` 的迭代元素是 `StringView`；传给 `String` 形参前 `.to_owned()`，拼接优先用插值；`String` 下标是 UTF-16 code unit，C ABI 字节转换显式走 `to_int().unsafe_to_char()`。
- **mbtx/脚本运行**：`@fs`、`@process.run` 等是 async，`async fn main` 需 import `moonbitlang/core/async` 与具体包；`@process.run(..., stdout=Collect)` 的 `stdout_text()` 要求子进程输出是合法 UTF-8，Python/PowerShell 打印中文可能触发 `encoding/utf8.Malformed.Malformed`，长测试或含非 ASCII 输出的命令用 `stdout=Inherit`（后台 job 可直接流式看进度）或重定向文件；不要把整场测试塞进 `Collect`，大输出可能撑满管道。
- **沙箱/复用**：mbtx 若因策略被拒（如启动子进程读 `NUL`），按工具提示升级重试；临时脚本放会话 scratch，调试工具脚本（`lines.mbtx`、`grep.mbtx`、`inventory.mbtx`、`ptx_audit.mbtx`）保留复用。
- **Git 自动化**：解析 `git diff-tree --name-only` / `ls-files` 文件列表时加 `-c core.quotepath=false`，否则中文路径被八进制引号转义导致 API 推送找不到 blob；双远端核对要同时看 `HEAD`、`main`、`master` 等所有 refs。
- **并行与资源**：跑 `moon test --target native --no-parallelize` 时不要并发 `moon check/build/test`；旧后台 job/服务进程先停，避免 exe 占用与 `_build` 争用；GPU/长测试放后台流式看输出，只在需要结果时等待。

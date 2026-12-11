# uid416 — 严格的形状描述文本 → 动态维度转换

面向 `rust-ndarray/ndarray`（基线 `4ada8b9d1`，即 `feat: add Dimension::from_slice (#1608)`）
新增的**纯增量**能力：把运行时形状描述文本（如 `"2,3"`）严格、可定位、可重试地转换为
`IxDyn` 动态维度。既有固定秩构造（`Ix0/Ix1/Ix2`、`Array0/Array1/Array2`、元组形状）与
合法二维结果完全不变；本次只新增模块、测试、示例与验收工具，`src/lib.rs` 仅增加模块声明与
重导出。

## 两道验收门禁（均已在本机 WSL Ubuntu-26.04 / rustc 1.93.1 实测通过）

1. **功能正确与兼容**：`tools/uid416/samples.json` 的 **41 个固定样本**（15 个成功、
   26 个失败）与独立维度清单逐项一致——成功样本的轴清单等于手写 `dims`（含零维 `[]`、
   零长轴 `[0]`、普通二维 `[2,3]`、前导/尾随/重复分隔、包装与空白排版、`usize::MAX`
   边界）；失败样本的 `axis`（0 基轴序号）与稳定 `code` 逐项断言。同一份清单由三套
   独立实现对拍：Rust 库解析器、`tests/uid416_shape_text_gate.rs` 进程内断言、
   `run_acceptance.py` 中独立编写的 Python 参考解析器 + 黑盒 CLI。既有
   `tests/dimension.rs`、`tests/ix0.rs`、`tests/ixdyn.rs` 全部通过；
   `cargo test -p ndarray` 全量（含 197 个 doctest）通过；
   `cargo build -p ndarray --no-default-features`（no_std + alloc）干净；
   `cargo fmt --all --check` 干净；新目标 `cargo clippy -- -D warnings` 干净，
   `cargo clippy --lib --features approx,serde,rayon` 无警告。
2. **状态生命周期**：每个非法轴都返回**确定**的 `(axis, code)`；解析是 `&str -> Result`
   纯函数，不持有/修改任何输入或全局状态，`ShapeTextParser` 只保存选项、无每次调用状态。
   验收驱动的 6 条 `坏文本 → 修正文本 → 原坏文本` 序列在**全新 CLI 进程**中验证：
   坏结果两次完全相同，修正后得到独立清单中的维度；进程内 10 个门禁测试还覆盖同一
   `ShapeTextParser` 反复失败/重试与 `FromStr` 重试。修正文本后可直接调用同一入口重试，
   无需任何复位。

一键复跑（约 1–3 分钟，含编译）：

```bash
python3 -I tools/uid416/run_acceptance.py
# 结果：tools/uid416/acceptance-report.json（10/10 checks）
# 同时复制到 artifacts/uid416-gate-report.json
```

仅运行 Rust 门禁：

```bash
cargo test --test uid416_shape_text_gate          # 10 tests
cargo test -p ndarray --doc                       # 197 doctests
```

黑盒 CLI：

```bash
cargo build --example uid416_shape_text_cli
target/debug/examples/uid416_shape_text_cli '2,3'
# {"ok":true,"ndim":2,"dims":[2,3]}
target/debug/examples/uid416_shape_text_cli '2;3'
# {"ok":false,"code":"invalid_character","kind":"InvalidCharacter","axis":0,"offset":1}
```

## 语法与身份规则（canonical strict dialect）

- 轴之间只允许 ASCII 逗号 `,`；每个轴是一段非空 ASCII 十进制数字 `0..9`，数值必须
  落在 `Ix = usize`（目标平台）内。
- **零维身份**：空文本 `""`，以及显式空包装 `"()"`、`"[]"`，都得到 `IxDyn(&[])`
  （`ndim() == 0`，等价 `Ix0`，可构造 `Array0`/零维 `ArrayD`，元素数为 1）。
- **零长轴身份**：`"0"` 得到 `IxDyn(&[0])`（`ndim() == 1`，该轴长度为 0，数组为空、
  `len() == 0`）；`"1,0,2"` 得到 `[1,0,2]`。二者严格不等价，测试中双向断言。
- 默认严格规范要求无前导零：`"01"`、`"007"`、`"2,03"` 报 `leading_zero`；唯一合法的
  规范零是单独的 `"0"`。需要容忍前导零时用 `parse_shape_lenient` /
  `ShapeParseOptions::lenient()`（`"01" -> [1]`）。
- 默认容忍轴两侧的 ASCII 空白填充（`"2, 3"`、`" 2 , 3 "`、`"(2, 3)"`），并接受一对
  匹配的外层 `(..)` 或 `[..]`（不改变轴编号）；数字内部空白（`"1 2"`）仍为
  `invalid_character`。`ShapeParseOptions::strict()` 连填充空白也拒绝。
- 任何非法字符——非法分隔符 `; : x × |`、正负号、`_`、`.`、非 ASCII 数字等——都锚定到
  **包含该字符的轴**，给出 0 基 `axis` 与原始输入字节偏移 `offset`。

## 稳定错误类别（不依赖本地化文案）

`ndarray::ShapeParseError` 携带结构化字段；程序化处理请匹配
`ShapeParseErrorKind` 或使用稳定 `code()` 字符串，`Display` 仅输出英文且内嵌同一 code：

| `kind` / `code` | 触发样本 | `axis` |
| --- | --- | --- |
| `EmptyAxis` / `empty_axis` | `,`、`,2`、`2,`、`2,,3`、`2,3,`、`2, ,3` | 空轴的 0 基序号 |
| `LeadingZero` / `leading_zero` | `01`、`00`、`007`、`2,03`、`1,00,3` | 带前导零的轴 |
| `InvalidCharacter` / `invalid_character` | `2;3`、`2,3;4`、`2:3`、`2x3`、`2×3`、`+2`、`-1`、`1_000`、`1.5`、`1 2`、`１２` | 非法字符所在轴 |
| `IntegerOverflow` / `integer_overflow` | `18446744073709551616`（u64::MAX+1）、40+ 位数字串 | 越界整数所在轴 |
| `RankMismatch` / `rank_mismatch` | `parse_shape_as::<Ix2>("2")` 等固定秩转换 | 整体错误（`axis=None`） |
| `InvalidSyntax` / `invalid_syntax` | 预留的整体结构类别 | `None` |

错误访问器：`kind()`、`code()`、`axis()` / `axis_index()`（`Option<usize>`）、
`offset()`（`Option<usize>` 字节偏移）、`token()`（出错轴原始片段，输入数据而非文案）；
错误实现 `PartialEq`/`Clone`/`Debug` 与 `std::error::Error`（std 下）。

## API 速查

```rust
use ndarray::shape_text::{parse_shape_text, parse_shape_lenient, parse_shape_with_options,
                          parse_shape_as, parse_dimension_list, ShapeTextParser,
                          ShapeParseOptions, ShapeParseErrorKind};
use ndarray::{IxDyn, Ix2, Dimension};
use std::str::FromStr;

// 主入口（默认严格规范）
let d: IxDyn = parse_shape_text("2,3")?;          // slice() == [2, 3]
assert_eq!(d.ndim(), 2);
assert_eq!(parse_shape_text("")?.slice(), &[]);    // 零维
assert_eq!(parse_shape_text("0")?.slice(), &[0]);  // 零长轴

// 标准 FromStr / 固有方法 / 短别名 / 兼容路径
let d: IxDyn = "2,3".parse()?;                     // FromStr
let d = IxDyn::parse_shape_text("2,3")?;          // 固有方法
let d = ndarray::parse_shape("2,3")?;              // 根重导出别名
let d = ndarray::shape_parse::parse_shape("2,3")?; // 兼容模块路径
let list: Vec<usize> = parse_dimension_list("2,3")?; // 直接拿独立维度清单

// 选项与可复用无状态解析器
let d = parse_shape_lenient("01")?;                // [1]，接受前导零
let parser = ShapeTextParser::with_options(ShapeParseOptions::strict());
let _ = parser.parse("2,3")?;

// 固定秩目标（经 Dimension::from_slice，秩不匹配返回 RankMismatch）
let m: Ix2 = parse_shape_as("2,3")?;
let a = ndarray::Array2::<f64>::zeros(m);          // 与 Array2::zeros((2,3)) 同形
```

解析结果可直接驱动既有数组构造，例如
`ArrayD::<f64>::zeros(parse_shape_text(text)?)`；零长轴形状构造出空数组，行为与
近期的零 strides/空数组修复（基线包含 #1611）一致。

## 交付物

| 路径 | 说明 |
| --- | --- |
| `src/shape_text.rs` | 核心：字符级分词器、语法/边界校验、`ShapeParseError(Kind)`、`ShapeParseOptions`、`ShapeTextParser`、`parse_shape_text/parse_shape/parse_shape_description/parse_shape_lenient/parse_shape_with_options/parse_dimension_list(_with_options)/parse_shape_as`、`impl FromStr for IxDyn`、`impl IxDyn { parse_shape_text, from_shape_text }`，含 2 个内联单测与 4 个 doctest |
| `src/shape_parse.rs` | `shape_parse` 兼容模块，glob 重导出完整公共 API |
| `src/lib.rs` | 新增 `pub mod shape_text;` / `pub mod shape_parse;` 与根级重导出；未改动任何既有项 |
| `tests/uid416_shape_text_gate.rs` | 10 个 `uid416_*` 门禁测试：固定样本对拍、身份区分、错误字段、lenient、FromStr、固定秩兼容、无副作用重试、数组构造、稳定 code、清单/根导出一致性 |
| `examples/uid416_shape_text_cli.rs` | 黑盒 JSON CLI（成功/失败均输出单个 JSON 对象，解析失败退出码 0） |
| `tools/uid416/samples.json` | 41 个固定样本 + 6 条重试序列的独立清单（oracle 数据） |
| `tools/uid416/run_acceptance.py` | 仅标准库的双门禁驱动（Rust 门禁、CLI 对拍、Python 独立 oracle、跨进程重试、既有套件、no_std、fmt），产出 `acceptance-report.json` |
| `tools/uid416/acceptance-report.json` | 最近一次 10/10 检查报告（运行脚本刷新） |

## 设计要点

- **纯函数 + 所有权错误**：不使用共享可变解析器、不使用 panic、不依赖全局/线程局部状态；
  错误 owned 且 `PartialEq`，可在测试与上层重试循环中反复比较。
- **轴定位精确**：字符级扫描在首个非法字符处停止，轴序号随逗号推进；偏移映射回原始输入
  字节位置（正确处理多字节字符如 `×`）。
- **严格但可用**：默认拒绝前导零与非法字符，同时容忍常见排版空白与包装；需要宽松数字
  方言时有显式选项，严格模式可关闭全部排版容忍。
- **兼容优先**：全部为新增公共 API 与测试/工具；既有 `shape()`（返回 `&[usize]`）、
  `raw_dim()`、固定秩构造、`Dimension::from_slice` 等入口行为不变；全量既有测试与
  doctest 回归通过。

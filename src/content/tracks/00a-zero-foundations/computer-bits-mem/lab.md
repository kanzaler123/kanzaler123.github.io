---
noteTitle: 动手实验代码
order: 1
---

# 二进制、浮点与存储延迟 · 动手实验代码

## Lab · 二进制、浮点与存储延迟 Kata (`computer-bits-mem`)

- **硬件要求**：Tier 0（纯 CPU，Python 3.10+ 标准库，零外部依赖）
- **红灯/绿灯验证**：`python scripts/run-labs.py --node computer-bits-mem`
- **参考答案自检**：`python scripts/run-labs.py --node computer-bits-mem --mode solution --no-record`
- **故障演练观察**：`python scripts/run-labs.py --node computer-bits-mem --mode bugs`

## Kata 动手步骤

1. 运行 `python scripts/run-labs.py --node computer-bits-mem`，确认初始状态为 **`[TODO]` 红灯**。
2. 打开 `exercise.py`，依次完成 4 个底层位运算与显存/延迟计算函数：
   - `inspect_fp32_bits(value)`：用 `struct` 拆出 IEEE-754 FP32 的符号位、8 位指数串、23 位尾数串、去偏指数与分类（`zero`/`subnormal`/`normal`/`inf`/`nan`）。
   - `simulate_bf16_round(value)`：使用**最近偶数舍入（Round-to-Nearest-Even, RNE）**将 FP32 精确舍入为 BF16 并还原为 Python `float`。
   - `estimate_model_memory_bytes(...)`：根据参数量、数据类型（`fp32`/`fp16`/`bf16`/`fp8`/`int8`/`int4`）与 KV 配置，精确算出权重字节数、KV Cache 字节数与总字节数。
   - `estimate_transfer_time_ms(size_bytes, bandwidth_gbps, latency_ms)`：基于物理传输公式 $T = T_{\text{latency}} + \text{Size}/\text{BW}$ 计算总耗时（毫秒）。
3. 运行测试直到 5/5 全绿！

## 分级提示（卡壳时再展开）

<details>
<summary>提示 1：inspect_fp32_bits 如何用位掩码提取 S / E / M？</summary>

- 先将浮点数打包为 32 位大端无符号整数：`bits = struct.unpack(">I", struct.pack(">f", float(value)))[0]`。
- `sign = (bits >> 31) & 1`
- `exp_raw = (bits >> 23) & 0xFF`（8 位，格式化为 `f"{exp_raw:08b}"`）
- `mant_raw = bits & 0x7FFFFF`（23 位，格式化为 `f"{mant_raw:023b}"`）
- 正常数（`0 < exp_raw < 255`）的真实指数 `exponent_unbiased = exp_raw - 127`；特殊值（`exp_raw == 0` 或 `255`）返回 `None`。

</details>

<details>
<summary>提示 2：simulate_bf16_round 的最近偶数舍入（RNE）经典位运算公式</summary>

- 拿到 FP32 的 32 位无符号整数 `u32`：
  - 若 `NaN`（`(u32 & 0x7FFFFFFF) > 0x7F800000`）：保留静默 NaN `(u32 & 0xFFFF0000) | 0x00400000`。
  - 若 `Inf`（`(u32 & 0x7FFFFFFF) == 0x7F800000`）：原样返回。
  - 普通数与零：`lsb = (u32 >> 16) & 1`，`rounded_u32 = (u32 + 0x7FFF + lsb) & 0xFFFF0000`，再用 `struct.unpack(">f", struct.pack(">I", rounded_u32))[0]` 还原为 `float`！
- 自己验证一下刚好卡在一半（低 16 位 `0x8000`）时：`lsb=0` 不进位，`lsb=1` 进位变偶数。

</details>

<details>
<summary>提示 3：estimate_model_memory_bytes 如何避免 int4 产生浮点误差？</summary>

- 建立位宽表 `DTYPE_BITS = {"fp32": 32, "fp16": 16, "bf16": 16, "fp8": 8, "int8": 8, "int4": 4}`。
- 统一用纯整数向上取整公式 `(count * bits + 7) // 8` 计算字节数，即使参数量达千亿级也不会出现浮点精度丢位！
- 别忘了 KV Cache 含 K 和 V **两份张量**，系数是 `2 * num_layers * num_kv_heads * head_dim * kv_tokens`。

</details>

## 故障演练 (`bugs.py`) 说明

运行 `python scripts/run-labs.py --node computer-bits-mem --mode bugs` 可直击两个真实深度学习数值灾难：
1. **Bug 1（大数吃小数 / Swamping）**：在 BF16 精度下向权重 `16.0` 连续累加 `1000` 次微小更新 `0.005`，结果权重一动不动，训练彻底停滞；改用 FP32 主权重累加则精确收敛。
2. **Bug 2（FP16 窄动态范围上溢爆炸）**：数值超过 `65504` 在 FP16 里瞬间变 `inf` 并污染为 `nan`，而同为 16 bit 的 BF16 稳如泰山。

## `exercise.py`

```python
"""Stage 0A · computer-bits-mem 红灯驱动 Kata 练习模板。

运行测试（初始应全部红灯 [TODO]）：
    python scripts/run-labs.py --node computer-bits-mem
"""

from __future__ import annotations


def inspect_fp32_bits(value: float) -> dict[str, int | str | None]:
    """拆解单精度浮点数（IEEE-754 FP32）的 32 位比特结构。

    返回字典必须包含以下 5 个键：
    - `"sign"`: int，0 表示正，1 表示负
    - `"exponent_bits"`: str，长度 8 的二进制字符串（如 `"01111111"`）
    - `"mantissa_bits"`: str，长度 23 的二进制字符串
    - `"exponent_unbiased"`: int | None；仅当为 normal 规范数时为 `exp_raw - 127`，否则为 None
    - `"kind"`: str，取值为 `"zero"` / `"subnormal"` / `"normal"` / `"inf"` / `"nan"` 之一
    """
    # TODO(Kata): 使用 struct.pack(">f", ...) 提取 FP32 符号、指数、尾数并分类
    raise NotImplementedError("TODO(Kata): implement inspect_fp32_bits")


def simulate_bf16_round(value: float) -> float:
    """将输入浮点数按 IEEE-754 最近偶数舍入（RNE）转换为 BF16（1+8+7）并还原为 float。

    要求：
    1. 正确处理 0.0、-0.0、+inf、-inf、NaN。
    2. 对普通 FP32 数值的低 16 位执行 Round-to-Nearest-Even（刚好卡在一半 `0x8000` 时向偶数位舍入）。
    3. 保留与 FP32 一致的 8 位指数动态范围（如 `1e30` 不会溢出）。
    """
    # TODO(Kata): 实现 BF16 Round-to-Nearest-Even 位级舍入
    raise NotImplementedError("TODO(Kata): implement simulate_bf16_round")


def estimate_model_memory_bytes(
    num_params: int,
    dtype: str,
    kv_tokens: int = 0,
    num_layers: int = 0,
    num_kv_heads: int = 0,
    head_dim: int = 0,
) -> dict[str, int]:
    """估算模型静态权重与 KV Cache 的精确字节占用。

    参数：
        num_params: 模型参数总数（必须 >= 0）。
        dtype: 数据类型字符串（不区分大小写），支持 `"fp32"`, `"fp16"`, `"bf16"`, `"fp8"`, `"int8"`, `"int4"`。
        kv_tokens, num_layers, num_kv_heads, head_dim: KV Cache 维度参数（均须 >= 0）。

    返回：
        `{"weights_bytes": int, "kv_cache_bytes": int, "total_bytes": int}`。
        若 dtype 未知或任意计数为负数，抛出 ValueError。
    """
    # TODO(Kata): 校验参数并按位宽精确计算权重、KV Cache 及总字节数
    raise NotImplementedError("TODO(Kata): implement estimate_model_memory_bytes")


def estimate_transfer_time_ms(
    size_bytes: int,
    bandwidth_gbps: float,
    latency_ms: float = 0.0,
) -> float:
    """根据传输模型 `T = latency_ms + (size_bytes / (bandwidth_gbps * 1e9)) * 1000` 计算总耗时（毫秒）。

    说明：
        `bandwidth_gbps` 的单位为 GB/s（十进制 `1e9` 字节/秒）。
        若 `size_bytes < 0`、`bandwidth_gbps <= 0` 或 `latency_ms < 0`，抛出 ValueError。
    """
    # TODO(Kata): 实现传输延迟 + 带宽耗时计算
    raise NotImplementedError("TODO(Kata): implement estimate_transfer_time_ms")
```

## `test_correctness.py`

```python
"""Stage 0A · computer-bits-mem 自动化单元测试。"""

from __future__ import annotations

import importlib
import math
import os
import struct
import unittest

mod = importlib.import_module(os.environ.get("LAB_TARGET", "exercise"))


class TestComputerBitsMem(unittest.TestCase):
    def test_inspect_fp32_bits_normal_and_special_values(self) -> None:
        one = mod.inspect_fp32_bits(1.0)
        self.assertEqual(one["sign"], 0)
        self.assertEqual(one["exponent_bits"], "01111111")
        self.assertEqual(one["mantissa_bits"], "0" * 23)
        self.assertEqual(one["exponent_unbiased"], 0)
        self.assertEqual(one["kind"], "normal")

        neg_half = mod.inspect_fp32_bits(-0.5)
        self.assertEqual(neg_half["sign"], 1)
        self.assertEqual(neg_half["exponent_unbiased"], -1)
        self.assertEqual(neg_half["kind"], "normal")

        self.assertEqual(mod.inspect_fp32_bits(0.0)["kind"], "zero")
        self.assertIsNone(mod.inspect_fp32_bits(0.0)["exponent_unbiased"])
        self.assertEqual(mod.inspect_fp32_bits(float("inf"))["kind"], "inf")
        self.assertEqual(mod.inspect_fp32_bits(float("nan"))["kind"], "nan")
        # 最小 FP32 次正规数 2^-149
        self.assertEqual(mod.inspect_fp32_bits(2.0**-149)["kind"], "subnormal")

    def test_simulate_bf16_round_rne_and_dynamic_range(self) -> None:
        # 1.0 精确表示
        self.assertEqual(mod.simulate_bf16_round(1.0), 1.0)
        # 大动态范围（远超 FP16 上限 65504），BF16 保留 8 位指数不溢出
        large = mod.simulate_bf16_round(1e30)
        self.assertTrue(math.isfinite(large))
        self.assertTrue(math.isclose(large, 1e30, rel_tol=1e-2))

        # 精确检验 Round-to-Nearest-Even (RNE) 刚好卡在半步长 0x8000 的行为：
        # 1.0 (LSB=0) + 0.5 ULP (0x3F808000) -> 应舍入回 1.0 (0x3F800000，偶数)
        tie_even = struct.unpack(">f", struct.pack(">I", 0x3F808000))[0]
        self.assertEqual(mod.simulate_bf16_round(tie_even), 1.0)
        # 1.0 + 1 ULP (LSB=1, 0x3F810000) + 0.5 ULP (0x3F818000) -> 应进位到 0x3F820000 (偶数)
        tie_odd = struct.unpack(">f", struct.pack(">I", 0x3F818000))[0]
        expected_up = struct.unpack(">f", struct.pack(">I", 0x3F820000))[0]
        self.assertEqual(mod.simulate_bf16_round(tie_odd), expected_up)

        # Inf & NaN
        self.assertTrue(math.isinf(mod.simulate_bf16_round(float("-inf"))))
        self.assertTrue(math.isnan(mod.simulate_bf16_round(float("nan"))))

    def test_estimate_model_memory_bytes_across_dtypes(self) -> None:
        # 8B 模型，32 层，8 个 GQA KV 头，head_dim=128，上下文 4096 Token，BF16
        res_bf16 = mod.estimate_model_memory_bytes(
            num_params=8_000_000_000,
            dtype="BF16",
            kv_tokens=4096,
            num_layers=32,
            num_kv_heads=8,
            head_dim=128,
        )
        self.assertEqual(res_bf16["weights_bytes"], 16_000_000_000)
        self.assertEqual(res_bf16["kv_cache_bytes"], 2 * 32 * 8 * 128 * 4096 * 2)
        self.assertEqual(res_bf16["total_bytes"], res_bf16["weights_bytes"] + res_bf16["kv_cache_bytes"])

        # INT4 仅权重应为 FP32 的 1/8
        res_int4 = mod.estimate_model_memory_bytes(num_params=7_000_000_000, dtype="int4")
        self.assertEqual(res_int4["weights_bytes"], 3_500_000_000)
        self.assertEqual(res_int4["kv_cache_bytes"], 0)

    def test_estimate_transfer_time_ms_latency_vs_bandwidth(self) -> None:
        # 14 GB 权重经 25 GB/s PCIe，固定延迟 0.02 ms -> 560.02 ms
        t_pcie = mod.estimate_transfer_time_ms(14_000_000_000, bandwidth_gbps=25.0, latency_ms=0.02)
        self.assertAlmostEqual(t_pcie, 560.02, places=6)

        # 100 KB 小包经 10 ms 延迟、1 GB/s 链路 -> 10.1 ms（延迟主导）
        t_small = mod.estimate_transfer_time_ms(100_000, bandwidth_gbps=1.0, latency_ms=10.0)
        self.assertAlmostEqual(t_small, 10.1, places=6)

    def test_invalid_arguments_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            mod.estimate_model_memory_bytes(100, dtype="fp64")
        with self.assertRaises(ValueError):
            mod.estimate_model_memory_bytes(-1, dtype="bf16")
        with self.assertRaises(ValueError):
            mod.estimate_transfer_time_ms(1000, bandwidth_gbps=0.0)
        with self.assertRaises(ValueError):
            mod.estimate_transfer_time_ms(-5, bandwidth_gbps=10.0)


if __name__ == "__main__":
    unittest.main()
```

## `bugs.py`

```python
"""Stage 0A · computer-bits-mem 真实生产故障演练（Fault-Injection Drill）。

运行方式：
    python scripts/run-labs.py --node computer-bits-mem --mode bugs
"""

from __future__ import annotations

import math
import struct

from solution import simulate_bf16_round


def demo_bug_1_bf16_swamping() -> None:
    print("=" * 68)
    print("[Bug 1] 大数吃小数（Swamping）：纯 BF16 累加微小梯度导致训练完全停滞")
    print("=" * 68)

    # 在 BF16 下，16.0 附近的最小步长 ULP = 16 * 2^-7 = 0.125；半步长 = 0.0625
    # 每次加上 0.01 (< 0.0625) 会被完全舍弃！
    w_bf16 = 16.0
    w_fp32 = 16.0
    grad_step = 0.01
    steps = 1000

    for _ in range(steps):
        w_bf16 = simulate_bf16_round(w_bf16 + grad_step)
        w_fp32 = w_fp32 + grad_step

    expected = 16.0 + steps * grad_step
    print(f"  初始权重 = 16.0，连续累加 {steps} 次步长 {grad_step}（理论值应为 {expected:.2f}）：")
    print(f"  [错误前] 纯 BF16 原地累加结果:    {w_bf16:.4f}  (1000 步梯度全部被吃掉，权重纹丝不动!)")
    print(f"  [修复后] FP32 Master Weight 累加: {w_fp32:.4f}  (误差 {abs(w_fp32 - expected):.2e}，再转 BF16={simulate_bf16_round(w_fp32):.4f})\n")


def demo_bug_2_fp16_overflow_vs_bf16() -> None:
    print("=" * 68)
    print("[Bug 2] FP16 上限仅 65504 导致激活/梯度上溢 inf -> NaN，BF16 轻松扛住")
    print("=" * 68)

    def to_fp16_safe(x: float) -> float:
        try:
            return struct.unpack(">e", struct.pack(">e", x))[0]
        except OverflowError:
            return math.copysign(float("inf"), x)

    raw_activation = 100_000.0
    fp16_val = to_fp16_safe(raw_activation)
    bf16_val = simulate_bf16_round(raw_activation)

    # 模拟 LayerNorm/Softmax 里的差值计算 (val - val)
    fp16_after_sub = fp16_val - fp16_val
    bf16_after_sub = bf16_val - bf16_val

    print(f"  原始激活值 = {raw_activation:,.1f}（超过 FP16 最大有限值 65,504）")
    print(f"  [错误前] 存入 FP16 -> {fp16_val} | 再做减法 (x - x) -> {fp16_after_sub} (整层变 NaN 炸毁训练!)")
    print(f"  [修复后] 存入 BF16 -> {bf16_val:,.1f} | 再做减法 (x - x) -> {bf16_after_sub:.1f} (8 位指数稳稳扛住!)")


if __name__ == "__main__":
    demo_bug_1_bf16_swamping()
    demo_bug_2_fp16_overflow_vs_bf16()
```

## `solution.py`（参考实现，建议先独立完成 `exercise.py`）

<details><summary>点击展开完整参考实现</summary>

```python
"""Stage 0A · computer-bits-mem 参考实现（纯 Python 标准库，零外部依赖）。"""

from __future__ import annotations

import struct

_DTYPE_BITS: dict[str, int] = {
    "fp32": 32,
    "fp16": 16,
    "bf16": 16,
    "fp8": 8,
    "int8": 8,
    "int4": 4,
}


def inspect_fp32_bits(value: float) -> dict[str, int | str | None]:
    """拆解单精度浮点数（IEEE-754 FP32）的 32 位比特结构。"""
    u32 = struct.unpack(">I", struct.pack(">f", float(value)))[0]
    sign = (u32 >> 31) & 1
    exp_raw = (u32 >> 23) & 0xFF
    mant_raw = u32 & 0x7FFFFF

    if exp_raw == 0:
        kind = "zero" if mant_raw == 0 else "subnormal"
        exp_unbiased: int | None = None
    elif exp_raw == 0xFF:
        kind = "inf" if mant_raw == 0 else "nan"
        exp_unbiased = None
    else:
        kind = "normal"
        exp_unbiased = exp_raw - 127

    return {
        "sign": sign,
        "exponent_bits": f"{exp_raw:08b}",
        "mantissa_bits": f"{mant_raw:023b}",
        "exponent_unbiased": exp_unbiased,
        "kind": kind,
    }


def simulate_bf16_round(value: float) -> float:
    """将输入浮点数按 IEEE-754 最近偶数舍入（RNE）转换为 BF16（1+8+7）并还原为 float。"""
    u32 = struct.unpack(">I", struct.pack(">f", float(value)))[0]
    abs_bits = u32 & 0x7FFFFFFF

    # NaN: 保留静默 NaN 标记位
    if abs_bits > 0x7F800000:
        qnan = (u32 & 0xFFFF0000) | 0x00400000
        return struct.unpack(">f", struct.pack(">I", qnan))[0]

    # +/-Inf 直接原样返回
    if abs_bits == 0x7F800000:
        return struct.unpack(">f", struct.pack(">I", u32))[0]

    # Round-to-Nearest-Even on lower 16 bits
    lsb = (u32 >> 16) & 1
    rounding_bias = 0x7FFF + lsb
    rounded_u32 = (u32 + rounding_bias) & 0xFFFF0000
    return struct.unpack(">f", struct.pack(">I", rounded_u32))[0]


def estimate_model_memory_bytes(
    num_params: int,
    dtype: str,
    kv_tokens: int = 0,
    num_layers: int = 0,
    num_kv_heads: int = 0,
    head_dim: int = 0,
) -> dict[str, int]:
    """估算模型静态权重与 KV Cache 的精确字节占用。"""
    key = dtype.strip().lower()
    if key not in _DTYPE_BITS:
        raise ValueError(f"Unsupported dtype: {dtype!r}. Expected one of {sorted(_DTYPE_BITS)}")
    for name, val in [
        ("num_params", num_params),
        ("kv_tokens", kv_tokens),
        ("num_layers", num_layers),
        ("num_kv_heads", num_kv_heads),
        ("head_dim", head_dim),
    ]:
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            raise ValueError(f"{name} must be a non-negative integer, got {val!r}")

    bits = _DTYPE_BITS[key]
    weights_bytes = (num_params * bits + 7) // 8
    kv_elems = 2 * num_layers * num_kv_heads * head_dim * kv_tokens
    kv_cache_bytes = (kv_elems * bits + 7) // 8
    return {
        "weights_bytes": weights_bytes,
        "kv_cache_bytes": kv_cache_bytes,
        "total_bytes": weights_bytes + kv_cache_bytes,
    }


def estimate_transfer_time_ms(
    size_bytes: int,
    bandwidth_gbps: float,
    latency_ms: float = 0.0,
) -> float:
    """根据延迟 + 带宽模型估算数据传输总耗时（毫秒）。"""
    if size_bytes < 0:
        raise ValueError(f"size_bytes must be >= 0, got {size_bytes}")
    if bandwidth_gbps <= 0:
        raise ValueError(f"bandwidth_gbps must be > 0, got {bandwidth_gbps}")
    if latency_ms < 0:
        raise ValueError(f"latency_ms must be >= 0, got {latency_ms}")
    return latency_ms + (size_bytes / (bandwidth_gbps * 1e9)) * 1000.0
```

</details>

---
id: micrograd-autograd
title: 手写微梯度自动微分
titleEn: Autograd from Scratch
stage: 数学微梯度层
stageEn: Math & Autograd
stageOrder: 1
order: 2
prereqs: [linalg-prob-intuition]
crossPrereqs: []
status: todo
deliverable: 用纯 Python 手写 micrograd 标量 Value DAG 自动微分引擎，通过有限差分与多分支梯度累加校验
---

# 手写微梯度自动微分

> **章节定位**：`loss.backward()` 看起来像 PyTorch 施展的魔法，但它的本质只是一张**有向无环计算图（DAG）+ 反向拓扑排序 + 链式法则累加**。本节用 ~100 行纯 Python 复刻 `karpathy/micrograd` 核心引擎，让你彻底看穿神经网络如何把最终 Loss 的“责任”逐层反传回每一个权重参数。

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具）

想象一家做奶茶的工厂流水线：`原茶(a) × 浓度(b) + 糖浆(c) = 最终甜度(L)`。顾客喝了一口觉得“太淡了，甜度必须提高”——现在老板要给每个原料工位分配调整方向，怎么分才科学？

1. **前向传播（Forward）= 边算边留“记账小票”**：每次做加法或乘法，不仅算出结果数字，还悄悄记下“我是哪两个原料算出来的、用了什么工序”。这样整条流水线跑完，就自动织成了一张**计算图（DAG）**。
2. **局部求导（Local Gradient）= 每道工序自己的“敏感度”**：
   - 加法工位 `z = x + y`：原料多加 1 份，结果就多 1 份，敏感度都是 `1`（相当于把上游催促原封不动同时传给两个原料）。
   - 乘法工位 `z = x * y`：如果 `x=2, y=3`，那么 `x` 多 1 份会让结果多 `y=3` 份，`y` 多 1 份会让结果多 `x=2` 份——**乘法反向时把对方的数值当杠杆**！
3. **反向传播（Backward）= 从终点倒着结账，遇到复用原料必须“累加账单”**：如果同一个糖浆桶 `x` 同时供给了两杯饮品（`y = x + x`），两边发回来的调整请求必须<strong>相加（`+=`）</strong>而绝不能覆盖（`=`），否则就会漏掉一半梯度！

运行下面 16 行极简玩具，亲眼看看手算反向梯度与“微调输入 0.0001 看输出变化”的结果一模一样：

```python
# 演示 f(x, w, b) = (w * x + b)^2 的手动前向记账与反向链式法则
x, w, b = 2.0, -3.0, 10.0

# 1) 前向计算并保存中间值
u = w * x        # -6.0
v = u + b        # 4.0
L = v ** 2       # 16.0

# 2) 从终点 L 倒着反传（链式法则：上游梯度 * 局部导数）
dL_dL = 1.0
dL_dv = dL_dL * (2 * v)   # 1 * 8 = 8.0
dL_du = dL_dv * 1.0       # 8.0
dL_db = dL_dv * 1.0       # 8.0
dL_dw = dL_du * x         # 8.0 * 2.0 = 16.0

# 3) 用有限差分 (f(w+eps)-f(w-eps))/(2*eps) 验算 dL/dw
eps = 1e-6
num_dw = (((w + eps) * x + b) ** 2 - ((w - eps) * x + b) ** 2) / (2 * eps)
print(f"L={L:.1f} | analytic dL/dw={dL_dw:.4f} | numeric dL/dw={num_dw:.4f}")
```

**本节只需先记住 3 个零门槛术语**：
- **计算图（Computation Graph / DAG）**：前向计算时动态记录下来的依赖网，每个节点记住自己的输入来源与反向求导闭包。
- **拓扑排序（Topological Sort）**：保证“先算完某个节点的所有下游消费者，再处理它自己”的严格排队顺序，否则上游梯度还没收齐就提前反传会算错。
- **梯度清零（`zero_grad`）**：每次反向传播为了支持多分支复用都用 `+=` 累加梯度，因此在**下一轮训练开始前必须把旧梯度手动归零**。

## 1. 为什么必须解决它？（第一性原理与真实痛点）

在进入 PyTorch 和 Transformer 之前亲手写一遍微梯度引擎，能让你一次性避开深度学习新手最容易栽跟头的三个隐蔽 Bug：

1. **钻石拓扑（残差连接）里的梯度覆盖 Bug**：Transformer 的核心骨架是 `y = x + Block(x)`，变量 `x` 同时通向残差直连和子层计算两条分支。如果在反向函数里错写成 `self.grad = out.grad * local`，后执行的分支会直接覆盖掉先执行分支传回的梯度，导致模型静默学坏却不报错！
2. **忘记 `zero_grad()` 导致训练震荡发散**：反向传播中 `+=` 既是救命特性（保证多分支正确求和），也是高频坑点——如果你在训练循环的每一步忘了调用 `optimizer.zero_grad()`，第 10 步的梯度里会混着第 1~9 步残留的历史梯度，参数更新彻底失控。
3. **不理解反向拓扑序为何不能简单“按节点直接递归”**：如果在钻石图 `L = (a + b) * (a + b)` 里直接从 `L` 递归调 `child._backward()` 而不做拓扑排序，共享节点会被重复访问甚至在梯度未收齐时提前向更早的输入传播，导致梯度呈指数级错误重复累加！

```mermaid
flowchart LR
    A["x = Value(3.0)"] --> M["u = x * x"]
    A --> ADD["y = u + x"]
    M --> ADD
    ADD --> L["L = tanh(y)"]

    L -. "1) dL/dL = 1.0" .-> ADD
    ADD -. "2) dL/du += dL/dy * 1" .-> M
    ADD -. "3) dL/dx += dL/dy * 1 (分支1)" .-> A
    M -. "4) dL/dx += dL/du * 2x (分支2累加!)" .-> A
```

## 2. 核心原理深挖

### 2.1 反向模式自动微分（Reverse-Mode AD）与多元链式法则

给定标量损失函数 $\mathcal{L}$ 经由中间节点图依赖于参数 $x$，若节点 $x$ 有多个直接下游消费者节点 $u_1, u_2, \dots, u_k$，多元链式法则给出精确的总伴随梯度（Adjoint）：

$$
\bar{x} \equiv \frac{\partial \mathcal{L}}{\partial x} = \sum_{j=1}^{k} \frac{\partial \mathcal{L}}{\partial u_j} \cdot \frac{\partial u_j}{\partial x} = \sum_{j=1}^{k} \bar{u}_j \cdot \frac{\partial u_j}{\partial x}
$$

这就是代码中每一个 `_backward()` 闭包必须写作 `child.grad += local_deriv * out.grad` 的严格数学来源！

对比**前向数值差分**与**反向自动微分**的复杂度差异（设参数量为 $P$，大模型中 $P \sim 10^9\text{–}10^{11}$）：
- **有限差分（Finite Difference）**：$\frac{\partial \mathcal{L}}{\partial x_i} \approx \frac{\mathcal{L}(x + \epsilon e_i) - \mathcal{L}(x - \epsilon e_i)}{2\epsilon}$，算全量梯度需要 $2P$ 次前向传播——对 10 亿参数模型绝无可能；它只用于**单元测试里的梯度体检（Gradcheck）**！
- **反向自动微分（Backprop）**：只需 **1 次前向 + 1 次反向**（总计算量约为前向的 $2\text{–}3\times$），一次性拿到全部 $P$ 个参数的精确梯度，复杂度与参数量 $P$ 无关！

### 2.2 原子算子的局部导数速查表

只需要实现以下 7 个原子运算的局部导数，就能组合出减法、除法、任意次幂、神经元激活与多层感知机：

| 算子 | 前向输出 $z$ | 局部导数 | 反向累加规则（上游梯度 $\bar{z}$） |
| :--- | :--- | :--- | :--- |
| **加法** | $z = a + b$ | $\frac{\partial z}{\partial a} = 1,\ \frac{\partial z}{\partial b} = 1$ | $\bar{a} \mathrel{+}= \bar{z},\ \bar{b} \mathrel{+}= \bar{z}$ |
| **乘法** | $z = a \cdot b$ | $\frac{\partial z}{\partial a} = b,\ \frac{\partial z}{\partial b} = a$ | $\bar{a} \mathrel{+}= b \cdot \bar{z},\ \bar{b} \mathrel{+}= a \cdot \bar{z}$ |
| **幂函数** | $z = a^c$（$c$ 为常数） | $\frac{\partial z}{\partial a} = c \cdot a^{c-1}$ | $\bar{a} \mathrel{+}= (c \cdot a^{c-1}) \cdot \bar{z}$ |
| **指数** | $z = e^a$ | $\frac{\partial z}{\partial a} = e^a = z$ | $\bar{a} \mathrel{+}= z \cdot \bar{z}$ |
| **ReLU** | $z = \max(0, a)$ | $\frac{\partial z}{\partial a} = \mathbf{1}[a > 0]$ | $\bar{a} \mathrel{+}= (1 \text{ if } a > 0 \text{ else } 0) \cdot \bar{z}$ |
| **Tanh** | $z = \tanh(a) = \frac{e^{2a}-1}{e^{2a}+1}$ | $\frac{\partial z}{\partial a} = 1 - \tanh^2(a) = 1 - z^2$ | $\bar{a} \mathrel{+}= (1 - z^2) \cdot \bar{z}$ |
| **组合派生** | 减法 $a + (-1)\cdot b$；除法 $a \cdot b^{-1}$ | 由上述原子算子自动复合 | 无需单独手写反向规则！ |

### 2.3 拓扑排序与 `backward()` 的严格不变量

反向传播必须保证：**任何节点 `v` 在调用 `v._backward()` 之前，所有以 `v` 为输入的下游节点都已经执行完毕**。

最简洁的构造方式是**后序深度优先搜索（Post-Order DFS）**：
1. 维护 `visited = set()` 与列表 `topo = []`。
2. 递归访问节点 `v` 的所有前置输入 `child in v._prev`，全部访问完成后再执行 `topo.append(v)`。
3. 此时 `topo` 中每个节点一定排在它的全部输入之后；因此 `reversed(topo)` 严格满足“下游消费者全部先于上游输入”。
4. 令终点 `self.grad = 1.0`，按 `for node in reversed(topo): node._backward()` 依次触发局部链式传播。

> **直通 Stage 0C（`pytorch-internals`）的显存视角**：看一眼乘法的反向闭包 `self.grad += other.data * out.grad`——为什么大模型训练显存爆炸？因为乘法和非线性层的反向闭包**必须把前向输入 `self.data`、`other.data` 或输出 `out.data` 一直留在内存里直到反向走过该节点**！这就是 PyTorch Autograd 显存大头 **Saved Tensors** 的物理起源。

## 3. 工程实战与最小可运行代码

下面是一段不到 65 行的完整最小 `Value` 自动微分引擎演示，无需任何外部包即可运行，亲手完成带菱形共享节点的反向传播与有限差分验算：

```python
import math


class Value:
    def __init__(self, data: float, _children: tuple["Value", ...] = (), _op: str = ""):
        self.data = float(data)
        self.grad = 0.0
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")

        def _backward():
            self.grad += out.grad
            other.grad += out.grad

        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")

        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = _backward
        return out

    def tanh(self):
        t = math.tanh(self.data)
        out = Value(t, (self,), "tanh")

        def _backward():
            self.grad += (1.0 - t * t) * out.grad

        out._backward = _backward
        return out

    def backward(self):
        topo, visited = [], set()

        def build(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build(child)
                topo.append(v)

        build(self)
        self.grad = 1.0
        for v in reversed(topo):
            v._backward()


if __name__ == "__main__":
    # 菱形计算图：a 被同时使用了 3 次，y = tanh(a * a + a + 0.5)
    a = Value(0.7)
    y = (a * a + a + 0.5).tanh()
    y.backward()

    eps = 1e-6
    f = lambda x: math.tanh(x * x + x + 0.5)
    num_grad = (f(0.7 + eps) - f(0.7 - eps)) / (2 * eps)
    print(f"y={y.data:.6f} | autograd dy/da={a.grad:.6f} | finite_diff={num_grad:.6f}")
```

## 4. 融通精讲：开源书 × 公开课 × 标杆源码 × 论文合流

### 4.1 从 `micrograd` 到现代张量 Autograd 引擎的演进谱系

| 标杆来源 | 核心机制 | 与本节点的对应关系 |
| :--- | :--- | :--- |
| **`karpathy/micrograd`** | `micrograd/engine.py`（94 行标量 `Value`）+ `micrograd/nn.py`（`Neuron`/`Layer`/`MLP`） | 本节点 Kata 的直系蓝本：用标量看清 DAG、拓扑序、`+=` 梯度累加与 `zero_grad()` |
| **`rasbt/LLMs-from-scratch`** | 附录 A 展示 PyTorch `requires_grad` 计算图与 `.backward()` 的等价对照 | 演示 `Value` 标量图升级为 `torch.Tensor` 向量图时，数学本质分毫不差，仅把标量乘法换成了并行矩阵乘（Vector-Jacobian Product, VJP） |
| **`stanford-cs336/assignment1-basics`** | 要求对自定义算子与优化器做精确梯度对账（对照 PyTorch autograd + 内存账本） | 揭示“为什么反向计算量是前向的 $2\times$”：对 $Y = XW$，反向必须算两个矩阵乘 $\nabla X = \nabla Y \cdot W^\top$ 和 $\nabla W = X^\top \cdot \nabla Y$ |
| **`karpathy/nanoGPT` & `nanochat`** | 训练循环中 `optimizer.zero_grad(set_to_none=True)` + `loss.backward()` + 梯度累积（Gradient Accumulation） | 梯度累积正是利用了 `+=` 机制：故意跳过 $K$ 个微批次的 `zero_grad()`，让梯度自动累加模拟超大 Batch，再一次性 `step()` 与清零！ |

### 4.2 为什么“标量 `micrograd`”值得每个 AI Infra 工程师亲手写一遍？

当你以后在 Stage 0C 看 PyTorch `torch/csrc/autograd/engine.cpp`，或者在 Stage 4 实现<strong>激活重计算（Activation Checkpointing / Gradient Checkpointing）</strong>时，会瞬间领悟：
- **Saved Tensors 显存瓶颈**：正是 `_backward()` 闭包捕获的前向中间值；
- **Activation Checkpointing**：就是前向故意不保存闭包里的中间激活，反向走到该节点前临时重新跑一遍前向，用 $33\%$ 额外算力换取数倍显存节省；
- **In-place 修改报错**：为什么 PyTorch 报错 `one of the variables needed for gradient computation has been modified by an inplace operation`？因为如果前向把 `self.data` 原地改掉了，反向闭包算 `self.data * out.grad` 时读到的就不再是前向快照了！

## 5. 知识掌握清单
- [ ] 讲清前向构图、后序 DFS 拓扑排序与倒序反向传播三步完整流程
- [ ] 能不查表写出 `+`、`*`、`pow`、`exp`、`relu`、`tanh` 六种原子算子的局部导数
- [ ] 理解为什么所有 `_backward()` 闭包必须写 `+=` 而不是 `=`，并能举出菱形图/残差连接的反例
- [ ] 理解为什么在每步参数更新前必须清空 `.grad`，以及梯度累积（Gradient Accumulation）如何反向利用这一机制
- [ ] 会写中心有限差分 `numerical_grad` 作为任意自动微分算子的独立体检工具
- [ ] 理解为何 `Value` 闭包捕获前向值正是 PyTorch 训练显存占用（Saved Tensors）的根源
- [ ] 完成 `./labs/exercise.py` 中的 `Value` 类与训练步并通过全部 5 项测试（含 PyTorch 对照）

## 6. 红灯驱动动手 Kata
本节点实验室位于 `./labs/`，纯 Python + `math` 实现（**Tier 0 CPU，零外部下载**）：

1. **先看红灯**：运行 `python scripts/run-labs.py --node micrograd-autograd --no-record`，确认 5 项测试处于 `[TODO]` 红灯状态。
2. **动手填空**：打开 `./labs/exercise.py`，完成：
   - `Value` 类的运算重载（`__add__`、`__radd__`、`__neg__`、`__sub__`、`__rsub__`、`__mul__`、`__rmul__`、`__pow__`、`__truediv__`、`__rtruediv__`、`relu`、`tanh`、`exp`）
   - `Value.backward()`（拓扑排序 + `self.grad = 1.0` + 倒序触发 `_backward()`）
   - `numerical_grad(fn, xs, eps=1e-5)`（中心有限差分梯度检查器）
   - `train_tiny_mlp_step(weights, bias, x, target, lr)`（前向 → 梯度清零 → 反向 → SGD 更新）
3. **转绿验收**：运行 `python scripts/run-labs.py --node micrograd-autograd`，确保 5/5 绿灯（包含多分支菱形累加、有限差分、PyTorch 梯度对照和收敛验证）。
4. **故障注入演练**：运行 `python scripts/run-labs.py --node micrograd-autograd --mode bugs --no-record`，亲眼观察 `=` 梯度覆盖与漏写 `zero_grad()` 如何摧毁训练。

## 7. 过关自检题（含折叠参考要点）

1. **如果一个表达式写成 `y = a * a`（两个输入都是同一个 `Value` 对象 `a`），为什么 `self.grad += other.data * out.grad` 和 `other.grad += self.data * out.grad` 会恰好得到正确导数 `2 * a.data`？如果错写成 `=` 会发生什么？**

<details>
<summary>参考思路与关键要点</summary>

- 当 `self` 和 `other` 指向同一个 Python 对象 `a` 时，两行代码依次对 `a.grad` 执行 `+= a.data * out.grad` 和 `+= a.data * out.grad`，合起来正好是 `2 * a.data * out.grad`，与 $\frac{d(a^2)}{da} = 2a$ 完全吻合。
- 如果写成 `=`，第二行会覆盖第一行，最终 `a.grad` 变成错误的一半值 `a.data * out.grad`！这就是 `+=` 同时解决自乘与多分支共享的威力。

</details>

2. **为什么 `backward()` 必须先做拓扑排序再倒序执行，而不能直接从终点 `L` 写一个递归函数“调完自己 `_backward()` 就立刻递归调子节点的 `_backward()`”？**

<details>
<summary>参考思路与关键要点</summary>

- 在菱形图（例如 `u = a + 1; v = a * 2; L = u * v`）中，节点 `a` 有两条通往终点 `L` 的路径。
- 如果不做拓扑排序而直接递归，沿 `L -> u -> a` 这条路径到达 `a` 时，`v` 还没有反传，此时 `a` 收集到的梯度是不完整的；更糟的是，沿着 `L -> v -> a` 还会第二次触发 `a` 的子树，在深层残差网络（如 32 层 Transformer）里重复访问次数会呈 $2^{32}$ 指数级爆炸！
- 拓扑排序保证了每个节点只被访问一次，且访问时来自所有下游消费者的梯度已全部到位。

</details>

3. **既然有限差分（Finite Difference）几行代码就能算出梯度，为什么实际训练大模型绝不能用它，而只用它写单元测试？**

<details>
<summary>参考思路与关键要点</summary>

- **计算复杂度不可接受**：对 $P$ 个参数做中心有限差分需要 $2P$ 次前向传播；对于 10 亿参数模型就是 20 亿次前向，而反向自动微分只需 1 次前向 + 1 次反向。
- **数值截断与舍入误差**：$\epsilon$ 太大有泰勒截断误差，$\epsilon$ 太小在浮点减法 $f(x+\epsilon) - f(x-\epsilon)$ 中会出现严重有效数字抵消（Catastrophic Cancellation）；自动微分则能算到机器精度。
- 但在小规模单元测试里，有限差分实现极简单且不依赖手写导数公式，是检验复杂算子反向推导是否写错的黄金标尺。

</details>

4. **在 PyTorch 训练循环里，为什么经常看到“连续跑 4 个 micro-batch 调 `loss.backward()`，第 4 步才调 `optimizer.step()` 和 `optimizer.zero_grad()`”？它与本节的 `Value` 机制有什么直接关系？**

<details>
<summary>参考思路与关键要点</summary>

- 这就是**梯度累积（Gradient Accumulation）**：单卡显存塞不下大 Batch（如 64）时，拆成 4 个 Batch=16 的微批次（每个 loss 除以 4），利用底层 Autograd 引擎默认执行 `param.grad += ...` 的累加契约，把 4 次反向传播的梯度自然求和到同一个 `.grad` 缓冲区里。
- 4 步凑齐后执行一次 `optimizer.step()`，再立刻 `zero_grad()` 清空进入下一个大 Batch，数学上严格等价于单次 Batch=64（不含 BatchNorm 时）。

</details>

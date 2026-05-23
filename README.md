# 建筑拱壳多目标优化程序说明书

> **Arch Shell Multi-Objective Optimization Framework**  
> 基于 Rhino/Grasshopper 参考模型，结合 Ladybug 环境模拟与 NSGA-II 进化算法，自动寻找最优建筑拱壳形态

---

## 目录

1. [程序框架与设计哲学](#1-程序框架与设计哲学)
2. [优化算法：NSGA-II](#2-优化算法nsga-ii)
3. [仿真方法](#3-仿真方法)
4. [重大改进](#4-重大改进)
5. [可扩展性](#5-可扩展性)
6. [运行流程详解](#6-运行流程详解)

---

## 1. 程序框架与设计哲学

### 1.1 整体架构

程序采用**模块化分层架构**，由 6 个核心模块组成，每个模块职责单一、接口清晰：

```
building-opt/
├── config.json              ← 用户配置文件（单一入口）
├── src/
│   ├── main.py              ← CLI 入口，编排全流程
│   ├── utils/
│   │   ├── config.py        ← 配置加载与校验（dataclass 验证）
│   │   └── log.py           ← 日志工具（控制台 + 文件）
│   ├── geometry/
│   │   └── transform.py     ← 几何生成：悬链线求解 + 放样网格
│   ├── simulation/
│   │   ├── solar.py         ← 太阳辐射仿真（Ladybug Radiance）
│   │   ├── daylight.py      ← 采光指标（开口面积 + 辐射度迭代）
│   │   ├── wind.py          ← 风荷载仿真（投影面积法）
│   │   └── evaluator.py     ← 仿真评估器（统一接口，返回 3 目标）
│   ├── optimization/
│   │   ├── problem.py       ← pymoo 问题定义（2 变量 3 目标）
│   │   └── runner.py        ← NSGA-II 运行器（检查点/恢复）
│   └── output/
│       ├── report.py        ← CSV 报表 + 文本摘要
│       ├── export.py        ← 3DM 模型导出（Rhino 格式）
│       └── visualization.py ← 2D 可视化（帕累托前沿、变量空间）
└── output/                  ← 输出目录（自动生成）
```

### 1.2 为什么要这样搭建

| 设计原则 | 说明 | 优势 |
|---------|------|------|
| **单一职责** | 每个模块只做一件事：geometry 只负责建模，simulation 只负责仿真计算，optimization 只负责寻优 | 模块可独立测试、独立修改，不会牵一发动全身 |
| **接口隔离** | 模块之间通过简单的函数签名或 Callable 接口通信 | 替换任意模块（如换 CFD 风工程求解器）不需要修改其他代码 |
| **配置驱动** | 所有可变参数集中在 `config.json`，避免硬编码 | 用户无需了解代码即可调整优化范围、仿真参数 |
| **数据流单向** | 配置→几何→仿真→优化→输出，数据沿固定方向流动 | 依赖清晰，调试时可定位到具体环节 |

### 1.3 框架优势总结

1. **可测试性**——每个模块可独立运行：`MockEvaluator` 可脱离 EPW/3DM 单独测试优化算法
2. **可恢复性**——NSGA-II 每 5 代自动保存检查点，支持 `--resume` 从中断处继续
3. **可观测性**——tqdm 进度条实时显示当前代数、最佳 CV 和风荷载，日志同时写入文件
4. **平台兼容**——纯 Python 实现，不依赖 Rhino 或 Grasshopper API，可在无 GUI 的服务器运行
5. **易扩展**——增加新目标函数、新变量、新约束只需修改 problem.py 中的几行

---

## 2. 优化算法：NSGA-II

### 2.1 算法选择

程序采用 **NSGA-II**（Non-dominated Sorting Genetic Algorithm II），这是多目标优化领域最经典的进化算法之一，由 Kalyanmoy Deb 于 2002 年提出。我们通过 `pymoo` 库实现。

### 2.2 问题定义

**决策变量（2 个）**：

| 变量 | 范围 | 步长 | 说明 |
|------|------|------|------|
| 跨度 `span` | 6.0 – 12.0 m | 0.5 m | 每个拱的宽度 |
| 悬链线长度 `catenary_length` | 10.0 – 13.0 m | 0.2 m | 拱壳的弧长，决定了矢高 |

**优化目标（3 个，前两个最小化，第三个最大化）**：

| 目标 | 方向 | 含义 | 公式 |
|------|------|------|------|
| `F[0]` 太阳辐射不均匀度 CV | 最小化 | 各面辐射值的离散程度，越低越均匀 | `CV = σ / μ` |
| `F[1]` 风荷载 (N) | 最小化 | 建筑所受总风荷载，越低越好 | `F = 0.5·ρ·Cd·A_proj·v²` |
| `F[2]` 室内采光量 (a.u.) | **最大化**（内部取负后最小化） | 拱壳开口面积 × 辐照度经辐射度迭代卷 | `Daylight = Σ(开口面 ∩ sky) · 反射贡献` |

**约束条件：**
- `catenary_length ≥ span + 0.5`（防止拱壳过于平坦导致退化解）
- 算法在评估前检查此条件，不满足则返回惩罚值

### 2.3 NSGA-II 的核心特点

1. **快速非支配排序**——将种群分层为多个帕累托前沿（Pareto Front），Front 1 是最优非支配解集
2. **拥挤度距离**——在同一前沿内，优先保留与其他解距离更大的解，保证解的多样性
3. **精英保留策略**——父代和子代合并后择优，优秀个体不会丢失
4. **无需权重设定**——与加权求和法不同，NSGA-II 一次性产生整个帕累托前沿，让决策者从一组最优解中选择

### 2.4 参数配置

| 参数 | 默认值 | 正式运行值 | 说明 |
|------|--------|-----------|------|
| 种群大小 | 30 | **50** | 每代保留的个体数 |
| 代数 | 20 | 20 | 进化代数 |
| 交叉概率 | 0.8 | 0.9 | SBX 模拟二进制交叉 |
| 变异概率 | 0.2 | 0.1 (eta=20) | PM 多项式变异 |
| 随机种子 | 42 | 42 | 可重复性 |
| 早停检测 | — | 每 3 代 | HV 停滞 ≥ 6 次(≈18代)时提前结束 |

### 2.5 NSGA-II 的优势

- **Pareto 方法的天然优势**：真实工程问题中各目标往往互相冲突（更大跨度改善通风但增加风荷载），NSGA-II 直接揭示这些权衡关系
- **离散变量友好**：我们的变量是离散的（span 以 0.5m 为步长），NSGA-II 的交叉变异算子天然支持离散编码
- **成熟可靠**：NSGA-II 是经过大量工程验证的基准算法，收敛性和分布性有理论保证
- **可扩展**：未来可无缝升级到 NSGA-III（高目标数）、U-NSGA-III（不确定优化）等变体

---

## 3. 仿真方法

### 3.1 太阳辐射仿真

#### 方法：Ladybug Radiance

基于 **Radiance** 反向光线追踪引擎，通过 `ladybug-radiance` Python 库调用。

**流程：**
1. **构建天空矩阵（SkyMatrix）**——从 EPW 气象文件读取全年逐时太阳辐射数据
2. **生成 Tregenza/Reinhart 天空穹顶**——将天空分割为 145（标准）或 577（高密度）个 patches
3. **计算视线遮挡矩阵（Intersection Matrix）**——通过 Radiance 的 `rtrace` 计算每个传感器点看向每个 sky patch 是否被遮挡
4. **辐射值计算**——矩阵乘法得到每个面/顶点的年总辐射量（kWh/m²）

**关键处理：**
- 传感器沿面法线外偏 0.1m，避免面自己遮挡自己
- 建筑网格自身作为遮挡物加入上下文（拱与拱之间的遮挡）
- 由于 OpenBLAS 的 `np.dot` 在此机器上会死锁，所有矩阵计算改写为 `np.sum(A * B, axis=1)`

#### 特点与优势

| 特性 | 说明 |
|------|------|
| **基于物理** | 不是经验公式，而是 Radiance 光线追踪引擎，精度高 |
| **全年逐时** | 覆盖 8760 小时的太阳位置与辐射强度，比仅计算夏至/冬至日更准确 |
| **自遮挡考虑** | 建筑本身的拱壳相互遮挡被计入，更贴近实际 |
| **CV 指标** | 以变异系数衡量均匀度，不受辐射绝对值影响，可公平比较不同跨度设计 |

### 3.2 风荷载仿真

#### 方法：投影面积法（Shape Factor Method）

采用简化的准静态风荷载模型，而非 CFD 计算。

**公式：**  
$$F = \frac{1}{2} \cdot \rho \cdot C_d \cdot A_{proj} \cdot v^2$$

其中：
- $\rho = 1.225$ kg/m³ —— 空气密度（20°C 海平面）
- $C_d = 1.0$ —— 阻力系数（可配置）
- $A_{proj}$ —— 风向上的投影面积（m²）
- $v = 10$ m/s —— 风速（可配置）

**投影面积计算：**  
每个面在风向的投影面积 = `face_area × |n·d̂|`，其中 n 是面法线，d̂ 是风向单位向量。只有迎风面（法线与风向夹角 > 90°）被计入。

#### 特点与优势

| 特性 | 说明 |
|------|------|
| **计算高效** | 每个设计点只需 O(N_face) 的向量运算，无需求解偏微分方程 |
| **形状敏感** | 能区分不同拱形态的受力差异（高拱 vs 低拱在风向上的投影不同） |
| **参数灵活** | Cd 值、风速、风向均可配置，支持多工况加权评估 |
| **与优化匹配** | 优化需要评估数百个设计点，CFD 计算成本不可接受 |

> **说明**：风荷载采用简化模型而非 CFD，是因为在优化框架中需要快速评估大量候选方案。最终确定的设计可以在 Rhino/CFD 中进一步精确验证。

### 3.3 采光仿真

#### 方法：后沿开口面积 + 辐射度迭代模型

采用轻量级物理近似模型，避免调用完整的 Radiance 采光仿真（成本过高）。

**流程：**
1. **提取开口区域**——识别每个拱的后沿（Z 向最低面）作为采光开口，计算其法线方向和面积
2. **直接光照**——开口面与天空穹顶的交集（未被其他拱/自遮挡的部分）产生直接光照贡献
3. **辐射度迭代**——相邻拱之间存在反射，迭代求解反射贡献（假设漫反射 Lambertian 表面）
4. **聚合指标**——所有开口面的总辐照度（直接 + 反射）作为采光得分

**采光公式：**
$$Daylight = \sum_{opening\ faces} \left( I_{direct} + I_{reflected}^{(1)} + I_{reflected}^{(2)} + \dots \right)$$

其中 $I_{reflected}^{(k+1)} = \rho \cdot A_j \cdot I_j^{(k)} \cdot F_{ij}$（$\rho$=反射率，$A_j$=面面积，$F_{ij}$=面间形状因子）

**特点：**

| 特性 | 说明 |
|------|------|
| **计算高效** | 每个设计点只需 O(N_faces²) 的矩阵运算，远快于 Radiance |
| **近似合理** | 开口面积和相邻拱反射是影响采光的主要因素 |
| **打破死锁** | 新增采光目标有效打破 2 目标优化中所有解收敛到最小跨度的死锁 |
| **定性排序** | 虽非精确照度值，但能正确区分不同设计的采光优劣 |

---

## 4. 重大改进

在开发过程中，针对初始原型进行了以下关键改进：

### 4.1 几何生成重构

| 改进前 | 改进后 |
|--------|--------|
| 使用 `compas` 库构建几何，依赖 Rhino 环境 | 纯 Python 计算悬链线 + 手动放样构建 Mesh3D，无 Rhino 依赖 |
| 单拱使用单一悬链线曲线 | **双曲线放样**：前缘使用 span+0.5 的短悬链线，后缘使用目标长度长悬链线，中间线性插值放样，精确匹配 Grasshopper 模型 |
| 固定 8 拱 Z 向错动 | 支持通过 `z_offsets` 配置任意高度排列 |

### 4.2 仿真引擎优化

| 改进前 | 改进后 |
|--------|--------|
| 使用 `RadiationStudy.compute()` 整体计算（调用 `np.dot` 矩阵乘法） | 改用 `sky_intersection_matrix()` + 逐元素乘法（`np.sum(A * B, axis=1)`），**绕过 OpenBLAS 死锁 bug** |
| 辐射计算不考虑自遮挡 | 将建筑网格自身也加入上下文遮挡，拱与拱之间互相遮挡 |
| 模拟使用整年 8760 小时 | 可按需设置 `hoys` 参数缩短计算时间 |

### 4.3 优化流水线增强

| 改进前 | 改进后 |
|--------|--------|
| 无进度显示，用户无法预估剩余时间 | 添加 **tqdm 进度条**，实时显示当前代数、最佳 CV 和风荷载，并估算剩余时间 |
| 检查点保存失败（pickle 包含 tqdm/logger 等不可序列化对象） | 保存前清除 `callback` 和 `display`，保存后恢复 |
| 不支持中断恢复 | 每 5 代自动保存 checkpoint，`--resume` 自动加载最近一次检查点继续 |
| 仅支持 integer 编码 | 显式使用 `IntegerRandomSampling` 配合 `vtype=int`，确保变量为离散索引 |

### 4.4 输出系统完善

| 改进前 | 改进后 |
|--------|--------|
| 仅输出 CSV | 增加：**CSV + TXT 摘要 + 3DM 模型 + 可视化 PNG + HTML** |
| 3DM 模型只导出单个 | 支持导出 top-k 解的独立 3DM 文件和组合对比文件 |
| 可视化仅 2D 散点图 | 增加 Plotly 3D 网格云图（太阳辐射/风荷载双视图），支持交互旋转和 NW 等轴测视角 |

### 4.5 第三目标：室内采光指标

为解决原 2 目标（CV + Wind）均随跨度减小而改善、导致全部帕累托解收敛到最小跨度(6.0m)的死锁问题，新增室内采光指标作为第 3 优化目标：

| 改进前 | 改进后 |
|--------|--------|
| 2 目标优化：`n_obj=2`, F = [CV, Wind] | **3 目标优化**：`n_obj=3`, F = [CV, Wind, -Daylight] |
| 所有最优解趋近最小跨度(6.0m)，无设计多样性 | 解分布显著扩展：span 6.0–12.0m，cat 10.6–13.0m，决策者可以综合考虑 |
| 无采光评估 | 新增 `daylight.py` 模块：后沿开口面积 + 辐射度迭代反射计算 |

**关键机制：**
- 跨度增大 → 后沿开口面积增大 → 采光量增加（权衡风荷载增加）
- 悬链线增长 → 拱壳变高 → 侧向开口增大 → 采光量增加（权衡均匀度变化）
- 辐射度迭代（2-3 次）模拟相邻拱之间的反射贡献，避免过度简化

### 4.6 配置与健壮性

| 改进前 | 改进后 |
|--------|--------|
| 配置无校验 | 增加 `_from_dict()` 递归校验，自动填默认值，跳过 `_` 开头的注释键 |
| 变量范围和步长无验证 | 增加 `span_min ≤ span_max`、`step > 0` 等断言 |
| 无 Mock 测试模式 | 增加 `--mock` 参数，使用解析解快速验证优化算法正确性 |

---

## 5. 可扩展性

该程序在设计上预留了多处扩展点：

### 5.1 新增设计变量

当前仅有 `span` 和 `catenary_length` 两个变量。如需增加：

1. 在 `config.json` 的 `"variables"` 段添加新变量（min/max/step）
2. 在 `VariableConfig` 中添加对应字段
3. 修改 `ArchOptimizationProblem.__init__` 中的 `n_var` 和 `xl`/`xu`
4. 在 `_evaluate()` 中将新变量传递给 `evaluator`
5. 在 `RealEvaluator.__call__()` 中接收并使用新变量

**示例**：增加拱数 `n_arches`（当前固定 8 拱）或仰角 `tilt_angle`

### 5.2 新增目标函数

优化目标不限于 CV 和风荷载：

- **建造成本**——通过拱的弧长估算材料用量
- **采光质量**——[✅ 已实现] 开口面积 + 辐射度迭代模型 (详见 3.3)
- **结构应力**——增加简单结构分析（如自重下的轴力估算）
- **碳排放**——结合材料用量和能源模拟

只需在 `_evaluate()` 中返回新的 F 值，并修改 `n_obj`。

### 5.3 替换仿真引擎

- **风荷载**：可将 `compute_wind_load()` 替换为 CFD 求解器调用（OpenFOAM 等），接口不变
- **能耗**：增加 `simulation/energy.py`，调用 EnergyPlus/Honeybee 进行全年能耗模拟
- **采光**：[✅ 已实现] 轻量辐射度迭代模型 (3.3)；如需更高精度，可通过 `ladybug-radiance` 的 `RadiationStudy` 输出照度数据替代

### 5.4 支持新的输入数据格式

- **几何输入**：`create_building()` 返回 `Mesh3D`，可替换为读取外部 3DM 或 STEP 文件
- **气象数据**：通过 `build_sky_matrix()` 支持任意 EPW 文件
- **地形/遮挡**：`evaluate_solar_radiation()` 的 `context_meshes` 参数可传入周边建筑、树木的网格

### 5.5 优化算法可替换

`pymoo` 支持数十种优化算法，只需修改 `runner.py` 中的 `setup()`：

| 场景 | 推荐算法 |
|------|---------|
| 2-3 目标 | NSGA-II（当前） |
| 4+ 目标 | NSGA-III / MOEA/D |
| 有不确定性 | U-NSGA-III |
| 单目标 | GA / CMA-ES |
| 约束严格 | C-NSGA-II |

### 5.6 部署扩展

- **并行评估**：当前使用 `ElementwiseProblem` 串行评估，可换为 `StarmapParallelization` 或 `Joblib` 实现并行
- **集群运行**：无 GUI 依赖，可直接部署到 HPC 集群或云服务器
- **持续优化**：`--resume` 支持在已有结果基础上追加代数

---

## 6. 运行流程详解

### 6.1 输入

程序需要三个输入文件：

```
├── config.json              ← 【必需】配置文件
├── weather.epw              ← 【必需】气象文件（EnergyPlus 格式）
└── object.3dm               ← 【可选】Rhino 参考模型（用于提取几何参数）
```

**config.json 的主要配置项：**

| 段 | 关键参数 | 说明 |
|----|---------|------|
| `optimization` | `population_size`, `n_gen` | 优化控制参数 |
| `variables` | `span_min/max/step`, `catenary_min/max/step` | 设计空间定义 |
| `geometry` | `arch_width`, `z_offsets` | 建筑几何参数 |
| `simulation` | `epw_file`, `wind_speed`, `wind_direction_degrees` | 仿真环境参数 |
| `output` | `output_dir`, `pareto_front_size` | 输出控制 |

### 6.2 运行流程（逐步骤）

```
┌─────────────────────────────────────────────────────────┐
│                   1. 配置加载                             │
│  load_config("config.json") → Config dataclass           │
│  → 验证变量范围、步长合理性                               │
│  → 字段自动匹配默认值                                     │
└─────────────────────┬───────────────────────────────────┘
                      ↓
┌─────────────────────────────────────────────────────────┐
│                   2. 构建评估器                           │
│  RealEvaluator(config)                                    │
│  → 延迟加载 SkyMatrix（首次评估时从 EPW 构建）              │
│  → 预存储风参数（速度、风向、Cd）                           │
└─────────────────────┬───────────────────────────────────┘
                      ↓
┌─────────────────────────────────────────────────────────┐
│                   3. 初始化优化问题                        │
│  ArchOptimizationProblem(variables, evaluator)            │
│  → 生成离散变量数组: span_values [6.0,6.5,...,12.0]       │
│     catenary_values [10.0,10.2,...,13.0]                  │
│  → 设置变量边界 xl=[0,0], xu=[12,15]                     │
│  → 设置约束: cat ≥ span + 0.5                            │
└─────────────────────┬───────────────────────────────────┘
                      ↓
┌─────────────────────────────────────────────────────────┐
│                   4. 配置 NSGA-II 算法                    │
│  NSGA2(pop_size, sampling, crossover, mutation)           │
│  → IntegerRandomSampling 初始种群                         │
│  → SBX 交叉 (prob=0.9) + PM 变异 (prob=0.1)              │
│  → 最大终止代数 = n_gen                                   │
└─────────────────────┬───────────────────────────────────┘
                      ↓
┌─────────────────────────────────────────────────────────┐
│                   5. 运行优化（核心循环）                   │
│                                                          │
│  for gen = 1 to n_gen:                                   │
│    │                                                     │
│    ├─ 5a. 评估种群个体                                    │
│    │   for each个体 (span_idx, cat_idx):                  │
│    │     → 将索引还原为实际值 span, cat_length             │
│    │     → 检查约束 cat_length ≥ span + 0.5               │
│    │       ├─ 不满足 → 返回 (1.0, 1e6, 惩罚值)            │
│    │       └─ 满足 → 执行仿真评估                          │
│    │                                                      │
│    │  ┌─ 仿真评估子流程 ──────────────────────────────┐   │
│    │  │  5a1. 几何生成                                  │   │
│    │  │  create_building(span, cat_length)               │   │
│    │  │  → 计算双悬链线（短/长）                          │   │
│    │  │  → 8 拱放样 → 合并 Mesh3D                        │   │
│    │  │                                                 │   │
│    │  │  5a2. 太阳辐射仿真                              │   │
│    │  │  evaluate_solar_radiation(mesh, sky_matrix)      │   │
│    │  │  → 传感器偏移 0.1m                               │   │
│    │  │  → sky_intersection_matrix (Radiance)            │   │
│    │  │  → 逐元素乘法求辐射值                             │   │
│    │  │  → 计算 CV 均匀度指标                             │   │
│    │  │                                                 │   │
│    │  │  5a3. 风荷载仿真                                │   │
│    │  │  compute_wind_load(mesh, wind_speed, dir, Cd)   │   │
│    │  │  → 遍历所有面计算投影面积                          │   │
│    │  │  → 合力公式 F = 0.5·ρ·Cd·A_proj·v²              │   │
│    │  └─────────────────────────────────────────────┘   │
│    │                                                     │
│    ├─ 5b. 非支配排序 + 拥挤度计算                         │
│    ├─ 5c. 选择、交叉、变异 → 产生子代                     │
│    ├─ 5d. 更新进度条（当前 gen / 最佳 CV / 最佳风荷载）    │
│    └─ 5e. 每 5 代保存检查点到磁盘                         │
│                                                          │
└─────────────────────┬───────────────────────────────────┘
                      ↓
┌─────────────────────────────────────────────────────────┐
│                   6. 结果提取                             │
│  get_results() → ParetoResults                           │
│  → 从最终种群中提取帕累托前沿                             │
│  → 将索引映射回实际变量值                                 │
│  → 过滤不可行解                                          │
└─────────────────────┬───────────────────────────────────┘
                      ↓
┌─────────────────────────────────────────────────────────┐
│                   7. 输出导出                             │
│                                                          │
│  ├─ optimization_results.csv  ← 所有帕累托解的详细数据    │
│  ├─ optimization_summary.txt ← 人类可读的优化报告         │
│  ├─ solutions_3dm/*.3dm      ← top-k 解的 Rhino 3DM 模型 │
│  ├─ pareto_front.png          ← 帕累托前沿散点图          │
│  └─ variable_space.png        ← 变量空间分布图            │
│                                                          │
└─────────────────────────────────────────────────────────┘
```

### 6.3 输出说明

| 输出文件 | 格式 | 内容 |
|---------|------|------|
| `optimization_results.csv` | CSV | 所有帕累托解的排名、span、catenary_length、CV、风荷载 |
| `optimization_summary.txt` | TXT | 配置快照、运行统计、目标范围、膝点最优解推荐 |
| `solutions_3dm/` | 3DM (Rhino) | 每个最优解的建筑网格模型，可直接在 Rhino 中打开 |
| `pareto_front.png` | PNG | 帕累托前沿 2D 散点图 |
| `variable_space.png` | PNG | 设计变量空间分布，颜色映射均匀度指标 |
| `pareto_3d_interactive.html` | HTML (Plotly) | **3D 交互帕累托面** — 三目标可视化，可旋转缩放 |
| `variable_space_3obj.png` | PNG | 3 目标变量的空间分布图 |
| | | |
| **正式运行（_formal 后缀）** | | |
| `optimization_results_formal.csv` | CSV | 50 个 Pareto 解完整数据 |
| `optimization_summary_formal.txt` | TXT | 正式运行文字摘要 + 膝点推荐 |
| `pareto_3d_formal.html` | HTML (Plotly) | 3D 交互帕累托面（pop=50, gen=20） |
| `pareto_2d_formal.png` | PNG | 2D CV vs Wind 颜色映射 Daylight |
| `variable_space_formal.png` | PNG | Span vs Cat 颜色映射 Daylight |
| `solutions_3d_html_formal/` | HTML × 19 | 每个唯一设计的 3D 网格预览（辐射着色） |
| `solutions_3dm_formal/` | 3DM × 19 | 每个唯一设计的 Rhino 3DM 模型 |

### 6.4 命令行用法

```bash
# 标准运行（需要 weather.epw 在 config.json 指定路径）
python -m src.main --config config.json

# Mock 模式（无需 EPW/3DM，使用解析解快速验证优化算法）
python -m src.main --config config.json --mock

# 从上次中断处恢复
python -m src.main --config config.json --resume

# 指定检查点文件恢复
python -m src.main --config config.json --checkpoint checkpoint_gen_10.pkl

# 覆盖输出目录
python -m src.main --config config.json --output-dir ./my_results

# 指定日志文件
python -m src.main --config config.json --log-file run.log
```

### 6.5 典型运行输出

**2 目标快速验证（mock 或小种群）：**
```
[2026-05-23 15:40:05] INFO     Loading configuration from: config.json
[2026-05-23 15:40:05] INFO     Configuration loaded: pop=30, gen=20, span=[6.0-12.0], catenary=[10.0-13.0]
[2026-05-23 15:40:05] INFO     Using RealEvaluator (ladybug + wind simulation)
[2026-05-23 15:40:05] INFO     Starting optimization (resume=False)...

Optimizing:   5%|██▌                   | 1/20 [00:44<14:06, 44.57s/gen] , CV=0.1487, Wind=2130N
Optimizing:  50%|██████████████████▌   | 10/20 [10:00<10:00, 60.00s/gen] , CV=0.0843, Wind=1997N
Optimizing: 100%|██████████████████████| 20/20 [20:06<00:00, 60.32s/gen] , CV=0.0843, Wind=1997N

[2026-05-23 16:00:12] INFO     Optimization completed in 1206.4 seconds
[2026-05-23 16:00:12] INFO     Pareto solutions found: 30
[2026-05-23 16:00:12] INFO     Results exported: output\optimization_results.csv
[2026-05-23 16:00:12] INFO     3DM files exported: 12
```

**3 目标正式运行（pop=50, 20 代, 含早停检测）：**
```
Optimizing:  15%|█████     | 3/20 [04:58<29:36] , CV=0.0912, Wind=1999N, Day=350.1, HV=490423.0, Stag=0/6
Optimizing:  30%|██████    | 6/20 [10:39<25:59] , CV=0.0878, Wind=1999N, Day=350.1, HV=502052.0, Stag=0/6
Optimizing:  45%|████████  | 9/20 [16:16<20:35] , CV=0.0793, Wind=1999N, Day=350.1, HV=525018.0, Stag=0/6
Optimizing:  60%|██████████| 12/20 [21:53<14:53] , CV=0.0793, Wind=1999N, Day=350.1, HV=526296.0, Stag=1/6
Optimizing:  90%|██████████| 18/20 [32:49<03:38] , CV=0.0793, Wind=1999N, Day=350.1, HV=526296.0, Stag=3/6
Optimizing: 100%|██████████| 20/20 [36:35<00:00] , CV=0.0793, Wind=1999N, Day=350.1, HV=526296.0, Stag=3/6

================================================================
  3-OBJECTIVE FORMAL RUN COMPLETE
================================================================
  Population:       50
  Generations:       20  (no early stop — HV improving)
  Elapsed time:    2195s  (≈36.5 min)
  Pareto solutions:  50  (19 unique design pairs)
  Knee point:       span=12.0m, cat=12.7m
  CV:               0.0849
  Wind load:      2449 N
  Daylight:       271.4 a.u.
  3D previews:     output/solutions_3d_html_formal/
================================================================
```

> **注意**：3 目标运行每代约需要 110s（受 daylight 辐射度迭代影响），而 2 目标约 60s。进度条显示 HV（Hypervolume）和 Stag（停滞计数），Stag ≥ 6 时自动提前终止。


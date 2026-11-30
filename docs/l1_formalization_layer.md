# 知识库 V3 · 第一层「符号定义与问题形式化层（L1 Formalization Layer）」架构设计

- **核心模块**：`src/rsi/kb/formal/`（`models.py`, `dimensions.py`, `validator.py`, `compiler.py`, `facade.py`）
- **定位**：整座知识库的**「跨学科科研类型系统 + 量纲与约束编译器 + 标准化问题规格」**——既面向 LLM 输出零歧义的数学宪法前缀，又面向代码/图谱提供确定性跨层校核。

## 1. 五大核心原语

1. **带类型与量纲的符号注册表（`TypedSymbol`）**
   - 每个符号绑定唯一 `code_identifier`、`latex_symbol`、`ValueType`、`unit`、跨学科 9 维量纲向量 `DimensionVector`（质量 $M$、长度 $L$、时间 $T$、电流 $I$、温度 $\Theta$、物质的量 $N$、信息 $\text{Bit}$、货币 $\$$、计数 $\#$）、合法值域 `[domain_min, domain_max]`、跨论文 `aliases` 与 `linked_world_node_id`。
2. **构念操作化契约（`OperationalContract`）**
   - 绑定抽象构念、目标符号、可计算公式、测量协议与实验通道，杜绝跨论文偷换口径。
3. **标准化数学问题元组 $\mathcal{P} = (\mathcal{D}, \mathcal{X}, \mathcal{Y}, \mathcal{C}, \mathcal{O})$（`FormalProblemSpec`）**
   - $\mathcal{D}$：`DomainSpace`（系统/群体、场景、边界条件、明确排除）
   - $\mathcal{X}$：`intervention_symbol_ids`（可控干预空间）
   - $\mathcal{Y}$：`primary_metric_symbol_id` + `guardrails` + `baseline_definition`
   - $\mathcal{C}$：`constraints`（硬性不变式 vs 工作假设）
   - $\mathcal{O}$：`ProblemParadigmType`（因果识别 / 机制发现 / 标度律 / 帕累托优化 / 边界证伪 / 归因估计）
4. **硬性不变式 vs 可演化工作假设（`FormalConstraint`）**
   - `is_hard_invariant=True` 对应冻结公理/守恒律；`is_hard_invariant=False` 对应工作假设。当 L2/L3 累积反例频繁撞击某条工作假设时，`check_assumption_pressure()` 自动触发 `FormalizationRevisionAlert`，引导通过 `revise_spec()` 发布带审计链的新版本 `v(k+1)`。
5. **双通道编译器与跨层校验器（`dimensions.py`, `validator.py`, `compiler.py`）**
   - **AST 量纲齐次性检查（`check_formula_dimensions`）**：自动校验公式中变量是否已注册、`+`/`-`/比较符两侧量纲是否一致、超越函数参数是否无量纲；
   - **跨层校验（`validate_all`）**：同时校核 L1 自身一致性、L2 节点单位与 SCM 方程量纲、L3 假设公式与护栏覆盖；
   - **双通道输出**：导出机器可检 JSON Contract（`export_machine_contract`）与高信息密度 LLM 前缀（`compile_formal_prompt_block`）。

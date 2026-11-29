# 代码审查报告 — 2026-11-29 21:00

## 审查范围
核心模块：`cage/model.py`（CAGE-Attention 模型、自定义 autograd 函数、Null attention）

## 审查结论：未发现需要修复的 bug 或方法论问题

### 代码质量评估

- **自定义 autograd 函数**：`_CalibAttn`、`_NullAttn`、`_RowEntropy` 的前向/反向实现正确
- **熵计算**：`_row_entropy` 使用 clamp + log 的安全路径，避免 p=0 时的 NaN
- **Null attention**：联合 softmax 的解析合并 `p_null = sigmoid(a_n - lse)` 数学等价于拼接法
- **消融开关验证**：`Cfg.__post_init__` 严格验证所有布尔消融开关类型
- **位置外推控制**：`set_pos_extrapolation` 提供 fold/zero 模式隔离位置向量外推的影响
- **分块注意力**：`_query_blocks` 的平衡分块策略正确

### 方法论评估

1. 消融设计完整（长度项、集中度项、归一化方式独立消融）
2. 主动控制安慰剂（shuffle entropy 保留参数/FLOPs 但破坏信息关联）
3. 位置外推控制（区分位置编码问题与注意力机制问题）

无需修改。

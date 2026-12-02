# Code Review 2026-12-02

## 审查范围
- `cage/model.py` — 核心模型模块（含 Attention、Block、CAGE、Cfg）
- `cage/_train_loop.py` — 训练循环与诊断统计
- `cage/_train_eval.py` — 评测与错误分类

## 审查结果

### 测试状态
- ⚠️ `test_dependency_conformance.py`: 1 个失败 — torch 版本与冻结 pin 不匹配（环境问题，非代码 bug）

### 代码质量评估

**优秀（无需修改）**：
1. **自定义 autograd 函数**：`_CalibAttn` 和 `_NullAttn` 的前向/反向实现数值正确，使用 scratch buffer 管理避免不必要的内存分配
2. **熵计算**：`_RowEntropy` 正确处理了 `p=0` 的边界情况（`clamp_min(eps)` 后取 `log`，sub-eps 条目置零）
3. **配置验证**：`Cfg.__post_init__` 对全部参数进行了严格类型和范围检查，包括 `bool` 冒充 `int` 的边缘情况
4. **消融开关**：`calib_use_len`/`calib_use_ent`/`calib_shuffle_ent` 等开关设计为单因素消融，默认值精确复现完整门控
5. **位置外推控制**：`set_pos_extrapolation` 提供了 fold/zero 模式，使长度泛化实验能分离位置嵌入外推与注意力机制的影响
6. **错误分类**：五类互斥错误桶（label_error > hard_structural > retrieval_miss > found_then_lost > readout_wrong）设计合理

### 科学方法论评估

**实验设计健全**：
1. 曝光分层分析（seen/unseen）区分记忆与上下文检索
2. 反事实值交换实验（value_swap/value_follow/value_stubborn）
3. 剂量-反应分析（exposure dose bins）
4. 主动控制安慰剂（shuffled entropy）隔离容量效应

## 结论
未发现代码 bug。`test_dependency_conformance` 失败是沙箱环境 torch 版本不匹配导致，非代码问题。

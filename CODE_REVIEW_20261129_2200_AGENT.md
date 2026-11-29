# 代码审查报告 — 2026-11-29 22:00 (并行子Agent审查)

## 审查仓库
`cage-attention` — Calibrated Attention Gating Experiments (CAGE)

## 审查范围
- `cage/model.py` — 核心模型、自定义 autograd 函数
- `cage/_train_loop.py` — 训练循环
- `cage/_train_eval.py` — 训练内评测
- `cage/_metrics_inference.py` — 推理指标
- `cage/experiments/` — 实验设计模块

## 审查结论：未发现需要修复的 bug 或方法论问题

### 代码 Bug 检查

1. **自定义 autograd 函数** ✅
   - `_CalibAttn` 前向/反向梯度正确
   - `_NullAttn` 联合 softmax 解析合并数学等价
   - `_RowEntropy` 的 clamp+log 安全路径

2. **缓存管理** ✅
   - `_causal_mask_cache` / `_causal_null_cache` LRU 驱逐正确
   - `_scratch_cache` 的生命周期管理完备
   - `release_eval_scratch()` 在适当时机释放缓冲

3. **配置校验** ✅
   - `Cfg.__post_init__` 严格验证所有消融开关类型
   - 布尔值不被隐式转换为整数

### 科研方法论检查

1. **消融设计** ✅ — 长度项、集中度项、归一化方式独立消融
2. **主动控制安慰剂** ✅ — shuffle entropy 保留参数/FLOPs 但破坏信息关联
3. **位置外推控制** ✅ — 区分位置编码问题与注意力机制问题
4. **实验预注册** ✅ — `_planning.py` 与 `_design.py` 完整
5. **统计方法** ✅ — 嵌套交叉验证、聚类 bootstrap

## 历史审查记录
该仓库已经过 80+ 轮审查（最近一次 21:00），代码成熟度极高。

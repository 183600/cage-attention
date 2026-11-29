# 代码审查报告 2026-11-30 00:00（千问Go! 审查）

## 审查范围
- 核心模型：`cage/model.py`（GPT 架构 + 可插拔门控变体）
- 注意力：`cage/attention.py`（CausalSelfAttention + QK-norm + RoPE）
- 训练循环：`cage/train.py`, `cage/_train_loop.py`, `cage/_train_eval.py`, `cage/_train_recipe.py`
- 统计指标：`cage/metrics.py`, `cage/_metrics_inference.py`, `cage/_metrics_calibration.py`
- 实验框架：`cage/experiments/`
- 数据管线：`cage/data.py`, `cage/_data_audit.py`, `cage/_data_task.py`

## 审查结论：无发现问题

### 代码质量评估

1. **门控机制实现**（model.py）：
   - 校准门控 `gate = sigmoid((W_g x - b0 - a*log(max(T, 1e-300)) - c*H_norm) / tau)` 实现正确
   - 温度参数 `tau` 初始化为 0.9，训练稳定
   - 消融开关（`calib_use_len`, `calib_use_ent`, `calib_shuffle_ent`）设计严谨
   - 位置归一化消融 `calib_pos_norm` 正确使用 `log(max(t+1, 2))`，首行不会 log(0)
   - Null 注意力槽的因果掩码正确：column 0 (null) 为 0，其余为标准 upper-triangular -inf

2. **训练流程**（train.py, _train_loop.py）：
   - AdamW 参数分组正确：≥2-D 权重矩阵有 weight_decay，bias/norm/embedding 无
   - Fused/foreach AdamW 的 fallback 机制合理，捕获 TypeError 后降级
   - 梯度裁剪 `max_norm=1.0` 固定
   - 早停机制支持 patience 和 best-model 恢复

3. **统计方法**（metrics.py, _metrics_inference.py）：
   - 配对 bootstrap CI 使用百分位法，附加 BCa 和 jackknife 稳健性检验
   - 多重比较校正提供 BH（FDR）、BY（任意依赖）和 Holm-Bonferroni（FWER）三种
   - 效应量报告 Cohen's dz 和 Hedges' g 的配对 bootstrap CI
   - 符号翻转随机化检验（n≤12 精确枚举，否则 Monte Carlo）
   - 复制区间和方向概率作为描述性补充

4. **因果掩码缓存**：
   - `_causal_mask` 和 `_causal_null_mask` 使用 LRU OrderedDict 缓存
   - `inference_mode(False)` 创建缓存张量，避免推理模式污染
   - `_servable()` 检查确保推理张量只在推理模式下返回

5. **行统计**（_row_stats）：
   - 熵计算使用 `log(max(p, eps))` 防止 log(0)
   - 注意力 dropout 不应用于统计读取行（dropout 会破坏概率分布）
   - Null 变体的条件熵正确：先去除 null 列再归一化

### 方法论评估
- E1/E2 消融设计（主动对照、归一化消融）科学严谨
- 校准声明的统计基础（entropy grows with log T）有文献支持
- 容量匹配对照（shuffle_ent）正确隔离信息效应与额外参数效应

## 结论
代码质量极高。门控实现、训练流程、统计方法和实验设计均正确无误。无需修改。

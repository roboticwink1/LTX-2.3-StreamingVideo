# Three-Stage Progressive Distillation for LTX-2 In-Context V2V

## Overview

三阶段渐进蒸馏，将双向 In-Context V2V 模型逐步蒸馏为：因果 + 少步 + CFG-free 的流式视频编辑模型。

```
Stage 1 (注意力蒸馏)     Stage 2 (步数蒸馏)     Stage 3 (CFG蒸馏)
双向 → 因果AR            50步 → 8步             CFG → CFG-free
   Teacher: 双向            Teacher: 因果50步       Teacher: 因果8步+CFG
   Student: +causal mask    Student: 8步schedule    Student: cfg_scale=1
```

## 文件结构

```
packages/ltx-trainer/
├── src/ltx_trainer/
│   ├── training_strategies/
│   │   ├── causal_distillation.py   ← 核心：三阶段蒸馏训练策略
│   │   └── __init__.py              ← 已注册新策略
│   └── distillation_trainer.py      ← 蒸馏 Trainer Mixin (管理 teacher/student)
├── configs/
│   ├── ltx2_distillation_stage1.yaml  ← Stage 1 配置
│   ├── ltx2_distillation_stage2.yaml  ← Stage 2 配置
│   └── ltx2_distillation_stage3.yaml  ← Stage 3 配置

packages/ltx-pipelines/
└── src/ltx_pipelines/
    └── causal_ar_pipeline.py         ← 因果 AR 推理 Pipeline
```

## 运行流程

### 前置：训练 Teacher 模型
```bash
# 等师兄数据开源后，用 in_context_v2v 配置训练双向教师模型
accelerate launch train.py --config configs/ltx2_in_context_v2v.yaml
```

### Stage 1：双向 → 因果
```bash
# 修改 ltx2_distillation_stage1.yaml 中的 teacher.model_path
accelerate launch train_distillation.py --config configs/ltx2_distillation_stage1.yaml
```

### Stage 2：50步 → 8步
```bash
# 修改 model.load_checkpoint 和 teacher.model_path 为 Stage 1 输出
accelerate launch train_distillation.py --config configs/ltx2_distillation_stage2.yaml
```

### Stage 3：CFG → CFG-free
```bash
# 修改 model.load_checkpoint 和 teacher.model_path 为 Stage 2 输出
accelerate launch train_distillation.py --config configs/ltx2_distillation_stage3.yaml
```

## 关键设计决策

### Causal Mask 类型
- `frame_causal` (推荐): 帧级因果，同帧内双向，不同帧因果
- `chunk_causal`: chunk 级因果，适合较长视频
- `full_causal`: 严格 token 级因果

### 蒸馏 Loss
Stage 1 & 2: `MSE(student_velocity, teacher_velocity.detach())`
Stage 3: `MSE(student_pred, (uncond + cfg_scale * (cond - uncond)).detach())`

### 位置编码
保持与 In-Context V2V 一致的协作位置编码（collaborative_position_encoding=true），
ref[i] 和 target[i] 共享时间坐标。

## 当前可验证

即使没有训练好的 teacher，也可以用 LTX-2.3 原始权重做 self-distillation 验证代码流程：
1. 将原始模型同时作为 teacher 和 student
2. Teacher: full attention → Student: causal mask
3. 验证 loss 能下降 = 代码逻辑正确

## TODO (等数据来后)

- [ ] 训练 In-Context V2V teacher 模型
- [ ] 运行 Stage 1 蒸馏
- [ ] 运行 Stage 2 蒸馏
- [ ] 运行 Stage 3 蒸馏
- [ ] 用 causal_ar_pipeline.py 测试推理效果
- [ ] KV cache 优化 (可选，推理加速)

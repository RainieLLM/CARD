# PEFT 聚类LoRA训练系统

基于用户聚类的LoRA训练系统，支持从k=1开始的聚类数量，为每个聚类训练专门的LoRA适配器。

## 🎯 核心特性

- **灵活聚类**: 支持从k=1开始的聚类数量设置
- **个性化LoRA**: 为每个聚类训练专门的LoRA适配器
- **多任务支持**: 支持摘要生成、主题写作、产品评论、邮件生成等任务
- **用户Profile**: 可选择是否使用用户profile信息
- **完整工作流**: 从embedding计算到LoRA训练的一站式流程
- **LongLaMP兼容**: 与longlamp_prompt_generator.py保持一致的prompt构建逻辑
- **多卡训练**: 支持多GPU并行训练，提升训练效率
- **参数配置**: 支持训练过程中的主要参数配置

## 📁 文件结构

```
peft/
├── embedding.py              # 用户embedding计算
├── clustering.py             # 聚类分析（支持k从1开始）
├── train_llm.py             # LoRA训练
├── preference_data_builder.py # 偏好数据构建
├── complete_workflow.py     # 完整工作流程
└── README.md                # 使用说明
```

## 🚀 快速开始

### 方法1: 一键执行完整流程

```bash
# 基础配置
python peft/complete_workflow.py \
    --data_path /path/to/training_data.json \
    --k_range 1-5 \
    --base_model meta-llama/Meta-Llama-3.1-8B-Instruct \
    --task_type generation_abstract \
    --use_profile

# 高级配置
python peft/complete_workflow.py \
    --data_path /path/to/training_data.json \
    --k_range 1-10 \
    --base_model meta-llama/Meta-Llama-3.1-8B-Instruct \
    --task_type topic_writing \
    --use_profile
```

### 方法2: 分步执行

#### 步骤1: 计算用户embedding

```bash
python peft/embedding.py \
    --data_path /path/to/training_data.json \
    --output_dir ./embeddings \
    --embedding_model all-mpnet-base-v2 \
    --device cuda
```

#### 步骤2: 聚类分析

```bash
# 从k=1开始到k=10
python peft/clustering.py \
    --embedding_dir ./embeddings \
    --output_dir ./clustering_results \
    --k_range 1-10

# 从k=1开始到k=5
python peft/clustering.py \
    --embedding_dir ./embeddings \
    --output_dir ./clustering_results \
    --k_range 1-5
```

#### 步骤3: LoRA训练

```bash
# 基础配置
python peft/train_llm.py \
    --data_path /path/to/training_data.json \
    --cluster_info_path ./clustering_results/cluster_info_k5_kmeans.json \
    --output_dir ./cluster_loras \
    --base_model meta-llama/Meta-Llama-3.1-8B-Instruct \
    --lora_r 64 \
    --lora_alpha 128 \
    --lora_dropout 0.1 \
    --task_type generation_abstract \
    --use_profile

# 多卡训练配置
python peft/train_llm.py \
    --data_path /path/to/training_data.json \
    --cluster_info_path ./clustering_results/cluster_info_k5_kmeans.json \
    --output_dir ./cluster_loras \
    --base_model meta-llama/Meta-Llama-3.1-8B-Instruct \
    --lora_r 64 \
    --lora_alpha 128 \
    --lora_dropout 0.1 \
    --num_epochs 15 \
    --batch_size 8 \
    --learning_rate 1e-4 \
    --warmup_steps 200 \
    --gradient_accumulation_steps 2 \
    --num_gpus 4 \
    --task_type generation_abstract \
    --use_profile
```

#### 步骤4: 偏好数据构建

```bash
# 基础配置
python peft/preference_data_builder.py \
    --test_data_path /path/to/test_data.json \
    --output_path ./preference_pairs.json \
    --base_model meta-llama/Meta-Llama-3.1-8B-Instruct \
    --cluster_info_path ./cluster_loras/cluster_info.json \
    --lora_base_path ./cluster_loras \
    --task_type generation_abstract \
    --max_length 256 \
    --temperature 0.3 \
    --num_pairs_per_user 5

# 多卡配置
python peft/preference_data_builder.py \
    --test_data_path /path/to/test_data.json \
    --output_path ./preference_pairs.json \
    --base_model meta-llama/Meta-Llama-3.1-8B-Instruct \
    --cluster_info_path ./cluster_loras/cluster_info.json \
    --lora_base_path ./cluster_loras \
    --task_type generation_abstract \
    --max_length 256 \
    --temperature 0.3 \
    --num_pairs_per_user 5 \
    --num_gpus 4
```

## 📊 聚类分析详解

### 支持k=1的特殊处理

当k=1时，系统会：
- 将所有用户分配到同一个聚类
- 计算所有用户embedding的均值作为聚类中心
- 为这个单一聚类训练一个通用的LoRA模型

### 聚类评估指标

- **轮廓系数 (Silhouette Score)**: 衡量聚类内聚性和分离性
- **Calinski-Harabasz指数**: 基于方差比的聚类质量评估
- **Davies-Bouldin指数**: 基于聚类内距离和聚类间距离的评估

### 聚类结果文件

```
clustering_results/
├── cluster_info_k1_kmeans.json    # k=1的聚类结果
├── cluster_info_k2_kmeans.json    # k=2的聚类结果
├── ...
├── cluster_info_k10_kmeans.json   # k=10的聚类结果
├── clustering_evaluation_report.json  # 评估报告
└── clustering_visualization.png       # 可视化图表
```

## 🔧 参数配置

### Embedding计算参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--data_path` | 训练数据文件路径 | 必需 |
| `--output_dir` | embedding输出目录 | `./embeddings` |
| `--embedding_model` | 嵌入模型名称 | `all-mpnet-base-v2` |
| `--device` | 计算设备 | `cuda` |

### 聚类分析参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--embedding_dir` | embedding数据目录 | `./embeddings` |
| `--output_dir` | 聚类结果输出目录 | `./clustering_results` |
| `--k_range` | 聚类数量范围 | `1-10` |

### LoRA训练参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--data_path` | 训练数据文件路径 | 必需 |
| `--cluster_info_path` | 聚类信息文件路径 | 必需 |
| `--output_dir` | LoRA模型输出目录 | `./cluster_loras` |
| `--base_model` | 基础模型名称 | `meta-llama/Meta-Llama-3.1-8B-Instruct` |
| `--lora_r` | LoRA rank | `64` |
| `--lora_alpha` | LoRA alpha | `128` |
| `--lora_dropout` | LoRA dropout | `0.1` |
| `--task_type` | 任务类型 | `generation_abstract` |
| `--use_profile` | 是否使用用户profile | `False` |

### 训练配置参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--num_epochs` | 训练轮数 | `10` |
| `--batch_size` | 批次大小 | `4` |
| `--learning_rate` | 学习率 | `2e-4` |
| `--warmup_steps` | 预热步数 | `100` |
| `--gradient_accumulation_steps` | 梯度累积步数 | `4` |
| `--save_steps` | 保存步数 | `200` |
| `--logging_steps` | 日志步数 | `10` |
| `--max_length` | 最大序列长度 | `512` |

### 多卡训练参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--num_gpus` | GPU数量 | `1` |
| `--device` | 训练设备 | `cuda` |

### 偏好数据构建参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--test_data_path` | 测试数据文件路径 | 必需 |
| `--output_path` | 偏好数据对输出路径 | `./preference_pairs.json` |
| `--base_model` | 基础模型名称 | `meta-llama/Meta-Llama-3.1-8B-Instruct` |
| `--embedding_model` | 嵌入模型名称 | `all-mpnet-base-v2` |
| `--cluster_info_path` | 聚类信息文件路径 | `./cluster_loras/cluster_info.json` |
| `--lora_base_path` | LoRA模型基础路径 | `./cluster_loras` |
| `--task_type` | 任务类型 | `generation_abstract` |
| `--max_length` | 生成答案的最大长度 | `256` |
| `--temperature` | 生成温度 | `0.3` |
| `--num_pairs_per_user` | 每个用户生成的偏好对数量 | `5` |
| `--num_gpus` | 使用的GPU数量 | 所有可用GPU |

## 🎯 任务类型支持

### 1. 摘要生成 (generation_abstract)
```bash
--task_type generation_abstract
```
适用于学术论文摘要生成任务，使用LongLaMP风格的prompt构建。

### 2. 主题写作 (topic_writing)
```bash
--task_type topic_writing
```
适用于主题总结和写作任务，使用LongLaMP风格的prompt构建。

### 3. 产品评论 (product_review_writing)
```bash
--task_type product_review_writing
```
适用于产品评论生成任务，使用LongLaMP风格的prompt构建。

### 4. 邮件生成 (email_generation)
```bash
--task_type email_generation
```
适用于邮件生成任务，使用LongLaMP风格的prompt构建。

## 🔧 LongLaMP兼容性

### Prompt构建逻辑
本系统与 `longlamp_prompt_generator.py` 保持完全一致的prompt构建逻辑：

- **摘要生成**: 使用 `create_abstract_paper_prompt` 方法
- **主题写作**: 使用 `create_generation_topic_prompt` 方法  
- **产品评论**: 使用 `create_generation_product_review_prompt` 方法
- **邮件生成**: 使用 `create_email_generation_prompt` 方法

### 关键特性
- **长度控制**: 使用tokenizer进行精确的长度控制
- **Profile集成**: 自动提取和整合用户profile信息
- **格式一致**: 与原始LongLaMP prompt格式完全一致

## 📊 偏好数据构建详解

### 核心功能
偏好数据构建器使用训练好的聚类LoRA模型生成正负样本对，为后续的用户偏好向量训练提供数据。

### 工作流程
1. **聚类分配**: 根据用户embedding分配到最近的聚类
2. **模型加载**: 为每个聚类加载对应的LoRA模型
3. **并行生成**: 使用多GPU并行生成偏好数据对
4. **实时保存**: 实时保存生成结果，避免数据丢失

### 生成策略
- **正样本**: 使用当前聚类的LoRA模型生成
- **负样本**: 使用不同温度参数生成，增加多样性
- **质量控制**: 过滤重复和低质量样本

### 输出格式
```json
[
    {
        "user_id": "user_1",
        "query": "Write a summary about AI",
        "positive": "AI is a rapidly developing field...",
        "negative": "AI technology has some limitations...",
        "cluster_id": 0,
        "gpu_id": 0,
        "pair_idx": 0,
        "task_type": "generation_abstract",
        "prompt": "Generated prompt with user profile..."
    }
]
```

## 📈 工作流程管理

### 查看所有步骤
```bash
python peft/complete_workflow.py --list_steps
```

### 预览命令（不执行）
```bash
python peft/complete_workflow.py --dry_run
```

### 从特定步骤开始
```bash
python peft/complete_workflow.py --start_from 2
```

### 执行到特定步骤
```bash
python peft/complete_workflow.py --stop_at 3
```

## 🔍 聚类结果分析

### 查看聚类评估报告
```bash
cat clustering_results/clustering_evaluation_report.json
```

### 查看可视化图表
```bash
# 查看聚类分析图表
open clustering_results/clustering_visualization.png
```

### 选择最佳聚类数量
系统会自动推荐最佳聚类数量，基于：
- 轮廓系数最高的k值
- Calinski-Harabasz指数最高的k值  
- Davies-Bouldin指数最低的k值
- 综合投票结果

## 📊 训练数据格式

```json
[
    {
        "name": "user_1",
        "input": "Write a summary about AI",
        "output": "AI is a rapidly developing field...",
        "profile": [
            {
                "title": "Machine Learning Basics",
                "abstract": "Introduction to machine learning concepts..."
            }
        ]
    }
]
```

## ⚡ 性能优化建议

### 1. GPU配置
- **H100**: 推荐 `lora_r=128`, `batch_size=8`, `num_gpus=4`
- **A100**: 推荐 `lora_r=64`, `batch_size=4`, `num_gpus=2`
- **V100**: 推荐 `lora_r=32`, `batch_size=2`, `num_gpus=1`

### 2. 多卡训练配置
```bash
# 4卡训练配置
python peft/train_llm.py \
    --num_gpus 4 \
    --batch_size 8 \
    --gradient_accumulation_steps 2 \
    --learning_rate 1e-4

# 2卡训练配置
python peft/train_llm.py \
    --num_gpus 2 \
    --batch_size 6 \
    --gradient_accumulation_steps 3 \
    --learning_rate 1.5e-4
```

### 3. 内存优化
```bash
# 减少LoRA参数
--lora_r 32 --lora_alpha 64

# 减少batch size
--batch_size 2

# 启用梯度检查点
--gradient_checkpointing
```

### 4. 聚类数量选择
- **小数据集**: k=1-3
- **中等数据集**: k=3-7
- **大数据集**: k=5-15

## 🐛 常见问题解决

### 1. 内存不足
```bash
# 减少LoRA参数
--lora_r 32 --lora_alpha 64

# 使用梯度检查点
--gradient_checkpointing
```

### 2. 聚类数量过多
```bash
# 限制聚类范围
--k_range 1-5
```

### 3. 训练不收敛
```bash
# 调整学习率
--learning_rate 1e-5

# 增加训练轮数
--num_train_epochs 20
```

## 📈 结果文件结构

```
cluster_loras/
├── cluster_info.json           # 全局聚类信息
├── cluster_0/                  # 聚类0的LoRA模型
│   ├── adapter_config.json
│   ├── adapter_model.bin
│   ├── cluster_info.json
│   └── tokenizer files
├── cluster_1/                  # 聚类1的LoRA模型
│   └── ...
└── cluster_n/                  # 聚类n的LoRA模型
    └── ...
```

## 🎯 使用建议

1. **首次使用**: 建议从k=1-5开始，观察聚类效果
2. **数据量**: 确保每个聚类有足够的训练样本（建议>10个）
3. **任务匹配**: 根据具体任务选择合适的task_type
4. **Profile使用**: 如果用户有丰富的profile信息，建议启用use_profile
5. **模型选择**: 根据GPU显存选择合适的base_model和lora_r

这个PEFT系统提供了完整的聚类到LoRA训练流程，支持灵活的聚类数量设置，特别适合个性化推荐和用户建模任务。

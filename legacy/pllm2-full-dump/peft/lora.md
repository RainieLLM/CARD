# 分步LoRA训练和推理指南

## 🎯 概述

这个脚本支持分步执行不同k值的LoRA微调，并生成指定格式的JSON结果。

## 📁 输出结构

```
dataset/lora_results/
├── lora_results_k1.json      # k=1的推理结果
├── lora_results_k5.json      # k=5的推理结果
├── lora_results_k10.json     # k=10的推理结果
├── lora_results_k50.json     # k=50的推理结果
├── lora_results_k100.json    # k=100的推理结果
└── summary_report.json       # 总结报告
```

## 🚀 使用方法

### 方法1: 一键运行所有k值

```bash
python peft/step_by_step_lora.py \
    --data_path /opt/tiger/PLLM1.0/dataset/topic_writing_user_train.json \
    --k_values 1,5,10,50,100 \
    --base_model meta-llama/Meta-Llama-3.1-8B-Instruct \
    --task_type generation_abstract \
    --use_profile \
    --num_gpus 8 \
    --num_epochs 15 \
    --batch_size 16 \
    --learning_rate 1e-4
```

### 方法2: 分步执行

#### 步骤1: 计算embedding
```bash
python peft/embedding.py \
    --data_path /opt/tiger/PLLM1.0/dataset/topic_writing_user_train.json \
    --output_dir ./embeddings \
    --embedding_model all-mpnet-base-v2 \
    --device cuda
```

#### 步骤2: 聚类分析 (k=1)
```bash
python peft/clustering.py \
    --embedding_dir ./embeddings \
    --output_dir ./clustering_results \
    --k_range 1-1
```

#### 步骤3: LoRA训练 (k=1)
```bash
python peft/train_llm.py \
    --data_path /opt/tiger/PLLM1.0/dataset/topic_writing_user_train.json \
    --cluster_info_path ./clustering_results/cluster_info_k1_kmeans.json \
    --output_dir ./cluster_loras_k1 \
    --base_model meta-llama/Meta-Llama-3.1-8B-Instruct \
    --lora_r 64 \
    --lora_alpha 128 \
    --lora_dropout 0.1 \
    --num_epochs 15 \
    --batch_size 8 \
    --learning_rate 1e-4 \
    --warmup_steps 100 \
    --gradient_accumulation_steps 4 \
    --save_steps 200 \
    --logging_steps 10 \
    --max_length 512 \
    --num_gpus 4 \
    --task_type generation_abstract \
    --use_profile
```

#### 步骤4: 推理并保存结果 (k=1)
```bash
python peft/simple_inference.py \
    --data_path /opt/tiger/PLLM1.0/dataset/topic_writing_user_train.json \
    --base_model meta-llama/Meta-Llama-3.1-8B-Instruct \
    --cluster_info_path ./clustering_results/cluster_info_k1_kmeans.json \
    --lora_base_path ./cluster_loras_k1 \
    --output_path dataset/lora_results/lora_results_k1.json \
    --task_type generation_abstract \
    --max_length 512 \
    --temperature 0.7 \
    --num_gpus 4
```

## 📊 输出格式

每个结果文件包含以下格式的JSON数据：

```json
[
  {
    "user_id": "Qinghua Huang",
    "query": "Generate an abstract for the title \"2-D DOA tracking using variational sparse Bayesian learning embedded with Kalman filter\" using the following items: 2-D DOA tracking, VSBL, Kalman filter, sparsity, accuracy.",
    "generated_answer": "Here is the paper's content:\n\nThis research proposes a novel method for 2-dimensional Direction of Arrival (DOA) estimation and tracking based on variational sparse Bayesian learning (VSBL). The proposed system embeds a Kalman filter to improve the performance of DOA estimation in real-time environments. \n\nThe proposed VSBL-KF algorithm incorporates two major components: the first one uses the prior information from the previous time step as the initialization, and the second one updates the parameters by maximizing the evidence lower bound (ELBO), which represents the trade-off between sparsity and accuracy. In order to increase the sparsity of the solution space, we use a Laplace prior distribution.\n\nTo evaluate the performance of our proposed algorithm, we compare it with other existing methods including MVDR, MUSIC, and ESPRIT. Experimental results show that our proposed VSBL-KF algorithm achieves higher accuracy than these traditional methods, especially in scenarios where there are many interfering signals.\n\nOur results demonstrate the effectiveness of the proposed VSBL-KF algorithm in 2-D DOA tracking tasks. By combining the advantages of VSBL and KF, the proposed algorithm can achieve better accuracy in DOA estimation while maintaining robustness against noise and interference.\n\nHere is an abstract for the paper:\n**",
    "ground_truth": "In this paper, we consider the 2-D direction-of-arrival (DOA) tracking problem. The signals are captured by a uniform spherical array and therefore can be analyzed in the spherical harmonics domain. Exploiting the sparsity of source DOAs in the whole angular region, we propose a novel DOA tracking method to estimate the source locations and trace their trajectories by using the variational sparse Bayesian learning (VSBL) embedded with Kalman filter (KF). First, a transition probabilities (TP) model is used to build the state transition process, which assumes that each source moves to its adjacent grids with equal probability. Second, the states are estimated by KF in the variational E-step of the VSBL and the variances of the state noise and measurement noise are learned in the variational M-step of the VSBL. Finally, the proposed method is extended to deal with the off-grid tracking problem. Simulations show that the proposed method has higher accuracy than VSBL and KF methods."
  }
]
```

## 🔧 参数说明

### 基础参数
- `--data_path`: 数据文件路径
- `--k_values`: k值列表，逗号分隔 (如: 1,5,10,50,100)
- `--base_model`: 基础模型名称
- `--task_type`: 任务类型
- `--use_profile`: 是否使用用户profile

### 训练参数
- `--num_gpus`: GPU数量
- `--lora_r`: LoRA rank
- `--lora_alpha`: LoRA alpha
- `--lora_dropout`: LoRA dropout
- `--num_epochs`: 训练轮数
- `--batch_size`: 批次大小
- `--learning_rate`: 学习率
- `--warmup_steps`: 预热步数
- `--gradient_accumulation_steps`: 梯度累积步数
- `--save_steps`: 保存步数
- `--logging_steps`: 日志步数
- `--max_length`: 最大序列长度

### 推理参数
- `--temperature`: 生成温度
- `--max_length`: 最大生成长度

## 📈 监控和调试

### 查看进度
```bash
# 查看当前运行的进程
ps aux | grep python

# 查看日志
tail -f workflow.log
```

### 检查结果
```bash
# 查看输出目录
ls -la dataset/lora_results/

# 查看结果文件
head -20 dataset/lora_results/lora_results_k1.json

# 查看总结报告
cat dataset/lora_results/summary_report.json
```

## 🎯 使用建议

1. **内存管理**: 对于大模型，建议使用较小的batch_size
2. **GPU使用**: 多GPU训练可以显著加速
3. **数据质量**: 确保输入数据格式正确
4. **结果验证**: 检查生成的JSON格式是否正确

## 🔍 故障排除

### 常见问题
1. **内存不足**: 减少batch_size或使用梯度累积
2. **GPU显存不足**: 使用更少的GPU或减少模型大小
3. **数据格式错误**: 检查输入数据格式
4. **模型加载失败**: 检查模型路径和权限

### 调试命令
```bash
# 检查GPU状态
nvidia-smi

# 检查磁盘空间
df -h

# 检查内存使用
free -h
```

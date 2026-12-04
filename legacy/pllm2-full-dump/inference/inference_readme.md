# 这个文件下下的脚本用来对testing data中的用户进行推理
1. result_generating脚本用来生成和保存所有的新用户结果
2. result_evaluating脚本用来评估所有的新用户结果


## 📁 文件结构
```
inference/
├── result_generating.py          # 生成答案脚本
├── result_evaluating.py          # 评估答案脚本
├── cluster_loras/              # 训练好的LoRA模型
│   ├── cluster_info.json       # 聚类信息
│   ├── cluster_0/              # 聚类0的LoRA模型
│   ├── cluster_1/              # 聚类1的LoRA模型
│   └── ...
└── README_TESTING.md           # 本文档
```
## 🚀 使用流程

### **第一步：生成答案**

# zero_shot推理脚本
nohup python zero_shot.py \
      --test_data_path /opt/tiger/PLLM1.0/dataset/topic_test.json \
      --output_path /opt/tiger/PLLM1.0/dataset/zero_shot_topic_answers.json \
      --num_gpus 4 \
      --batch_size 64 \
      --max_length 512 \
      --temperature 0.3 > zero_generating.log 2>&1 &

   python generating.py \
       --test_data_path /opt/tiger/PLLM1.0/test_tiny.json \
       --output_path /opt/tiger/PLLM1.0/dataset/generated_tiny_answers.json \
       --base_model meta-llama/Llama-2-7b-hf \
       --embedding_model all-mpnet-base-v2 \
       --cluster_info_path /opt/tiger/PLLM1.0/clustering/cluster_loras/cluster_info.json \
       --lora_base_path /opt/tiger/PLLM1.0/clustering/cluster_loras \
       --max_length 512 \
       --temperature 0.3 \
       --batch_size 4



# 这是最重要的运行代码
nohup python generating.py \
  --test_data_path /opt/tiger/PLLM1.0/dataset/processed_data/abstract_test.json \
  --output_path /opt/tiger/PLLM1.0/dataset/generated_answers.json \
  --base_model meta-llama/Meta-Llama-3.1-8B-Instruct \
  --embedding_model all-mpnet-base-v2 \
  --cluster_info_path /opt/tiger/PLLM1.0/clustering/cluster_loras/cluster_info.json \
  --lora_base_path /opt/tiger/PLLM1.0/clustering/cluster_loras \
  --max_length 128 \
  --temperature 0.3 \
  --num_gpus 4 > generating.log 2>&1 &



### **第二步：评估答案**

```bash
python evaluate_testing.py \
    --results_path /opt/tiger/PLLM1.0/dataset/generated_answers.json \
    --output_dir /opt/tiger/PLLM1.0/dataset/evaluation_results \
    --create_visualizations
```
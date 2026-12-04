# 模块化聚类LoRA训练系统

# 注意安装： 
pip install flash-attn --use-pep517 --no-build-isolation

pip install huggingface_hub 
huggingface-cli login 
huggingface token: <HF_TOKEN_REDACTED>

在clustering文件夹下将所有步骤拆分为三步3:
1. 文本embeddding并保存
2. 聚类并且尝试不同的K值然后可视化
3. 让每个cluster中的用户来训练单独的lora参数



# 分步运行： 
# Step 1: 计算embedding
python embedding.py \
    --data_path /opt/tiger/PLLM1.0/dataset/processed_data/abstract_train.json \
    --output_dir /opt/tiger/PLLM1.0/dataset/embeddings

# Step 2: 聚类分析
python clustering.py \
    --embedding_dir /opt/tiger/PLLM1.0/dataset/embeddings \
    --output_dir /opt/tiger/PLLM1.0/dataset/clustering_results \
    --k_range 5-5



# 现在用的和longlamp一样的promp模版（用来微调）：用train_llm.py
nohup python train_llm.py \
    --data_path /opt/tiger/PLLM1.0/dataset/processed_data/abstract_train.json \
    --cluster_info_path /opt/tiger/PLLM1.0/dataset/clustering_results/cluster_info_k5_kmeans.json \
    --use_profile \
    --task_type generation_abstract > training_lora.log 2>&1 &




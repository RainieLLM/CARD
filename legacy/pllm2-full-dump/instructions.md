# 每次进来这个项目要做的事情：
pip install -r requirements.txt

# 登陆hugging face
huggingface-cli login 

<HF_TOKEN_REDACTED>


# 下载数据集
python dataloader/lamp_dataset_downloader.py --task 4 --setting user --output_dir ./lamp_dataset

python dataloader/lamp_downloader.py --task topic_writing_user --output_dir ./dataset
python3 dataloader/lamp_downloader.py --task product_review_user --output_dir ./dataset
python3 dataloader/lamp_downloader.py --task abstract_generation_user --output_dir ./dataset

    tasks = [
        "abstract_generation_user",
        "topic_writing_user", 
        "product_review_user",
        "email_generation_user",
        "product_review_rating_user",
        "movie_recommendation_user",
        "news_classification_user"
    ]


# gpu_utils: 对GPU进行压测
1. gpu_stress.py: 对GPU进行压测

python3 gpu_utils/gpu_stress.py --duration 5 --target_utilization 0.7

# 下面是每个文件夹的作用



# inference推理:
1. evaluate_testing.py: 评估推理结果
2. zero_shot.py: zero_shot推理结果，多卡运行版本
3. generating.py: 使用clsuter lora推理结果，多卡运行版本

## zero-shot 推理脚本、
cd inference
nohup python zero_shot.py \
  --test_data_path /opt/tiger/PLLM1.0/dataset/topic_test.json \
  --output_path /opt/tiger/PLLM1.0/dataset/zero_shot_topic_answers.json \
  --base_model meta-llama/Meta-Llama-3.1-8B-Instruct \
  --task product_review_writing \
  --profile_data_path /path/to/review_data.json \
  --ret_type bm25 \
  --num_retrieve 2 > zero_generating.log 2>&1 &

  python zero_shot.py \
  --test_data_path /opt/tiger/PLLM1.0/dataset/topic_test.json \
  --output_path /opt/tiger/PLLM1.0/dataset/zero_shot_topic_answers.json \
  --base_model meta-llama/Meta-Llama-3.1-8B-Instruct

  # evaluation 代码
  python eval/evaluate_results.py \
  --results_path /opt/tiger/PLLM1.0/dataset/results/topic_writing_bm25_results.json \
  --output_path /opt/tiger/PLLM1.0/dataset/reports/topic_writing_bm25_evaluation_report.json \
  --task topic_writing

  # cluster_lora: 聚类lora训练
1. embedding.py: 计算embedding
2. clustering.py: 聚类分析
3. train_llm.py: 训练lora模型
## cd cluster_lora

Step 1: 计算embedding
python embedding.py \
    --data_path /opt/tiger/PLLM1.0/dataset/processed_data/abstract_train.json \
    --output_dir /opt/tiger/PLLM1.0/dataset/embeddings

Step 2: 聚类分析
python clustering.py \
    --embedding_dir /opt/tiger/PLLM1.0/dataset/embeddings \
    --output_dir /opt/tiger/PLLM1.0/dataset/clustering_results \
    --k_range 5-5


现在用的和longlamp一样的promp模版（用来微调）：用train_llm.py
nohup python train_llm.py \
    --data_path /opt/tiger/PLLM1.0/dataset/processed_data/abstract_train.json \
    --cluster_info_path /opt/tiger/PLLM1.0/dataset/clustering_results/cluster_info_k5_kmeans.json \
    --use_profile \
    --task_type generation_abstract > training_lora.log 2>&1 &

# 重新启动多GPU版本
python multi_gpu_preference_data.py \
  --input-data /opt/tiger/PLLM2.0/dataset/processed_data/abstract_train.json \
  --use-remote \
  --use-lora \
  --remote-repo "meta-llama/Meta-Llama-3.1-8B-Instruct" \
  --cluster-loras-dir /opt/tiger/PLLM2.0/clustering/cluster_loras \
  --cluster-info-path /opt/tiger/PLLM2.0/clustering/cluster_loras/cluster_info.json \
  --num-gpus 4 \
  --batch-size 4 \
  --output-dir ./output

  # 单GPU优化运行
nohup python build_preference_dataset.py \
  --input-data /opt/tiger/PLLM2.0/dataset/processed_data/abstract_train.json \
  --use-remote \
  --use-lora \
  --remote-repo "meta-llama/Meta-Llama-3.1-8B-Instruct" \
  --cluster-loras-dir /opt/tiger/PLLM2.0/clustering/cluster_loras \
  --cluster-info-path /opt/tiger/PLLM2.0/clustering/cluster_loras/cluster_info.json \
  --num-gpus 1 \
  --batch-size 8 \
  --output-dir ./output1 > building_preference_data_aug28.log 2>&1 &



nohup python multi_gpu_preference_data.py \
  --use-remote \
  --remote-repo "meta-llama/Meta-Llama-3.1-8B-Instruct" \
  --use-lora \
  --cluster-loras-dir /opt/tiger/PLLM2.0/clustering/cluster_loras \
  --force-remote \
  --num-gpus 1 \
  --batch-size 16 \
  --output-dir ./output_aug29 > building_preference_data.log29 2>&1 &
# zero_shot脚本可以实现zero_shot，还有两种RAG模式

输出的格式：
{
  "user_id": "user_1",
  "query": "Write a summary about AI",
  "generated_answer": "AI is a rapidly developing field...",
  "ground_truth": "Artificial Intelligence is..."
}

# zero shot完整参数脚本


  nohup python zero_shot.py \
  --test_data_path /opt/tiger/PLLM1.0/dataset/product_review_user_test.json \
  --output_path /opt/tiger/PLLM1.0/dataset/zero_shot_review_answers.json \
  --base_model meta-llama/Meta-Llama-3.1-8B-Instruct > review_zero_shot_inference.log 2>&1 &

nohup python zero_shot.py \
  --test_data_path /opt/tiger/PLLM1.0/dataset/product_review_user_test.json \
  --output_path /opt/tiger/PLLM1.0/dataset/results/product_review_zero_shot_results.json \
  --base_model meta-llama/Meta-Llama-3.1-8B-Instruct \
  --task product_review \
  --max_length 256 \
  --temperature 0.7 \
  --batch_size 64 \
  --num_gpus 8 > review_zero_shot_inference.log 2>&1 &

nohup python zero_shot.py \
  --test_data_path /opt/tiger/PLLM1.0/dataset/product_review_user_test.json \
  --output_path /opt/tiger/PLLM1.0/dataset/results/product_review_zero_shot_results.json \
  --base_model meta-llama/Meta-Llama-3.1-8B-Instruct \
  --task product_review_writing \
  --max_length 256 \
  --temperature 0.7 \
  --batch_size 64 \
  --num_gpus 8 > review_zero_shot_inference.log 2>&1 &



# 评估脚本
python eval/evaluate_results.py \
  --results_path /opt/tiger/PLLM1.0/dataset/topic_writing_zero_shot_results.json \
  --output_path /opt/tiger/PLLM1.0/dataset/reports/topic_writing_zero_shot_eval.json

# RAG推理版本
  nohup python zero_shot.py \
  --test_data_path /opt/tiger/PLLM1.0/dataset/topic_writing_user_test.json \
  --output_path /opt/tiger/PLLM1.0/dataset/results/topic_writing_bm25_results.json \
  --base_model meta-llama/Meta-Llama-3.1-8B-Instruct \
  --task topic_writing \
  --use_rag \
  --ret_type contriver \
  --num_retrieve 4 \
  --batch_size 64 \
  --num_gpus 8 > contriver_inference.log 2>&1 &

# 例子
python inference/zero_shot.py \
  --test_data_path ./data/product_test.json \
  --output_path ./results/rag_product.json \
  --base_model meta-llama/Meta-Llama-3.1-8B-Instruct \
  --task product_review_writing \
  --use_rag \
  --profile_data_path ./data/product_profiles.json \
  --ret_type bm25 \
  --num_retrieve 2 \
  --temperature 0.6

# 多GPU版本
nohup python zero_shot.py \
  --test_data_path /opt/tiger/PLLM1.0/dataset/product_review_user_test.json \
  --output_path /opt/tiger/PLLM1.0/dataset/zero_shot_review_answers.json \
  --base_model meta-llama/Meta-Llama-3.1-8B-Instruct \
  --task product_review_writing \
  --temperature 0.7 \
  --max_length 256 \
  --batch_size 64 \
  --num_gpus 8 > review_zero_shot_inference.log 2>&1 &


from datasets import load_dataset
'''
数据集下载到本地,不需要git push
模型训练结果保存在云盘
'''

# ds = load_dataset("LongLaMP/LongLaMP", "abstract_generation_user")
# ds['train'].to_json("/opt/tiger/PLLM1.0/dataset/abstract_train.json", force_ascii=False)
# ds['test'].to_json("/opt/tiger/PLLM1.0/dataset/abstract_test.json", force_ascii=False)

# ds = load_dataset("LongLaMP/LongLaMP", "product_review_user")
# ds['train'].to_json("/opt/tiger/PLLM1.0/dataset/review_train.json", force_ascii=False)
# ds['test'].to_json("/opt/tiger/PLLM1.0/dataset/review_test.json", force_ascii=False)

ds = load_dataset("LongLaMP/LongLaMP", "topic_writing_user")
ds['train'].to_json("/opt/tiger/PLLM1.0/dataset/topic_train.json", force_ascii=False)
ds['test'].to_json("/opt/tiger/PLLM1.0/dataset/topic_test.json", force_ascii=False)


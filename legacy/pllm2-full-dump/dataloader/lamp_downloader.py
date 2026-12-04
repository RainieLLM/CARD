"""
增强版数据下载和处理脚本
支持多种LaMP任务的数据下载和预处理
python dataloader/data_download_enhanced.py --task abstract_generation_user --output_dir ./dataset
"""

from torch.utils.data import Dataset
import json
import datasets
import torch
import os
from typing import List, Dict, Any, Optional
import argparse


def get_all_labels(task: str) -> List[str]:
    """获取不同LaMP任务的标签列表"""
    if task == "LaMP-1":
        return ["[1]", "[2]"]
    elif task == "LaMP-2":
        return ['sci-fi', 'based on a book', 'comedy', 'action', 'twist ending', 'dystopia', 
                'dark comedy', 'classic', 'psychology', 'fantasy', 'romance', 'thought-provoking', 
                'social commentary', 'violence', 'true story']
    elif task == "LaMP-3":
        return ["1", "2", "3", "4", "5"]
    elif task == "LaMP-4":
        return []
    elif task == "LaMP-5":
        return []
    elif task == "LaMP-6":
        return []
    elif task == "LaMP-7":
        return []
    else:
        return []


def create_preprocessor(tokenizer, max_length: int):
    """创建基础数据预处理器"""
    def preprocess_dataset(examples):
        inputs = [example for example in examples["source"]]
        targets = [example for example in examples["target"]]
        model_inputs = tokenizer(inputs, text_target=targets, max_length=max_length, truncation=True)
        return model_inputs
    return preprocess_dataset


def create_preprocessor_scores(tokenizer, max_length: int):
    """创建带评分的数据预处理器"""
    def preprocess_dataset(examples):
        inputs = [example for example in examples["source"]]
        targets = [example for example in examples["target"]]
        model_inputs = tokenizer(inputs, text_target=targets, max_length=max_length, truncation=True)
        model_inputs['id_1'] = examples['id_1']
        model_inputs['id_2'] = examples['id_2']
        return model_inputs
    return preprocess_dataset


def create_preprocessor_scores_seq(tokenizer, max_length: int):
    """创建序列评分的预处理器"""
    def preprocess_dataset(examples):
        inputs = [example for example in examples["source"]]
        targets = [example for example in examples["target"]]
        model_inputs = tokenizer(inputs, text_target=targets, max_length=max_length, truncation=True)
        model_inputs['id'] = examples['id']
        return model_inputs
    return preprocess_dataset


def convert_to_hf_dataset(dataset: Dataset, cache_dir: str) -> datasets.Dataset:
    """将PyTorch数据集转换为HuggingFace数据集"""
    def gen():
        for idx in range(len(dataset)):
            yield dataset[idx]
    return datasets.Dataset.from_generator(gen, cache_dir=cache_dir)


class GeneralSeq2SeqDataset(Dataset):
    """通用序列到序列数据集类"""
    
    def __init__(self, data_addr: str, use_profile: bool, task: str, create_prompt=None) -> None:
        super().__init__()
        with open(data_addr, 'r', encoding='utf-8') as file:
            self.data = json.load(file)
        self.use_profile = use_profile
        self.task = task
        assert not (use_profile ^ (create_prompt is not None)), "You should provide a prompt maker function when you use profile"
        self.create_prompt = create_prompt

    def __getitem__(self, index: int) -> Dict[str, Any]:
        if self.use_profile:
            return {
                "id": self.data[index]['id'],
                "source": self.create_prompt(self.data[index]['input'], self.data[index]['profile'], self.task),
                "target": self.data[index]['output']
            }
        else:
            return {
                "id": self.data[index]['id'],
                "source": self.data[index]['input'],
                "target": self.data[index]['output']
            }
    
    def __len__(self) -> int:
        return len(self.data)


class GeneralSeq2SeqForScoreGenerationDataset(Dataset):
    """用于评分生成的序列到序列数据集类"""
    
    def __init__(self, data_addr: str, use_profile: bool, task: str, create_prompt=None, max_prof_size: int = -1) -> None:
        super().__init__()
        with open(data_addr, 'r', encoding='utf-8') as file:
            self.data = json.load(file)
        self.use_profile = use_profile
        self.task = task
        assert not (use_profile ^ (create_prompt is not None)), "You should provide a prompt maker function when you use profile"
        self.create_prompt = create_prompt
        self.max_prof_size = max_prof_size
        self.size = 0
        self.index_dict = dict()
        
        for i, x in enumerate(self.data):
            for j, y in enumerate(x['profile']):
                if max_prof_size == -1 or j < self.max_prof_size:
                    self.index_dict[self.size] = (i, j)
                    self.size += 1

    def __getitem__(self, index: int) -> Dict[str, Any]:
        self.use_profile = True
        i, j = self.index_dict[index]
        if self.use_profile:
            return {
                "source": self.create_prompt(self.data[i]['input'], [self.data[i]['profile'][j]], self.task),
                "target": self.data[i]['output'],
                "id_1": self.data[i]['id'],
                "id_2": self.data[i]['profile'][j]['id']
            }
        else:
            return {
                "source": self.data[index]['input'],
                "target": self.data[index]['output']
            }
    
    def __len__(self) -> int:
        return self.size


def download_longlamp_dataset(task: str, output_dir: str = "./dataset") -> None:
    """下载LongLaMP数据集"""
    print(f"正在下载LongLaMP数据集，任务: {task}")
    
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)
    
    try:
        # 下载数据集
        ds = datasets.load_dataset("LongLaMP/LongLaMP", task)
        
        # 保存训练集
        train_path = os.path.join(output_dir, f"{task}_train.json")
        ds['train'].to_json(train_path, force_ascii=False)
        print(f"训练集已保存到: {train_path}")
        
        # 保存测试集
        test_path = os.path.join(output_dir, f"{task}_test.json")
        ds['test'].to_json(test_path, force_ascii=False)
        print(f"测试集已保存到: {test_path}")
        
        # 如果有验证集，也保存
        if 'validation' in ds:
            val_path = os.path.join(output_dir, f"{task}_validation.json")
            ds['validation'].to_json(val_path, force_ascii=False)
            print(f"验证集已保存到: {val_path}")
        
        print(f"✅ 任务 {task} 的数据下载完成！")
        
    except Exception as e:
        print(f"❌ 下载任务 {task} 的数据时出错: {e}")


def download_all_longlamp_tasks(output_dir: str = "./dataset") -> None:
    """下载所有LongLaMP任务的数据"""
    tasks = [
        "abstract_generation_user",
        "topic_writing_user", 
        "product_review_writing_user",
        "email_generation_user",
        "product_review_rating_user",
        "movie_recommendation_user",
        "news_classification_user"
    ]
    
    print(f"开始下载所有LongLaMP任务数据到: {output_dir}")
    
    for task in tasks:
        try:
            download_longlamp_dataset(task, output_dir)
        except Exception as e:
            print(f"跳过任务 {task}: {e}")
            continue
    
    print("🎉 所有任务数据下载完成！")


def create_sample_data(output_dir: str = "./dataset") -> None:
    """创建示例数据用于测试"""
    sample_data = [
        {
            "id": "sample_1",
            "input": "请写一篇关于人工智能的摘要",
            "output": "人工智能是计算机科学的一个分支，旨在创建能够执行通常需要人类智能的任务的系统。",
            "profile": [
                {
                    "id": "prof_1",
                    "text": "AI技术正在快速发展"
                }
            ]
        },
        {
            "id": "sample_2", 
            "input": "写一个产品评论",
            "output": "这个产品非常好用，推荐购买！",
            "profile": [
                {
                    "id": "prof_2",
                    "reviewText": "我喜欢这个产品的设计"
                }
            ]
        }
    ]
    
    os.makedirs(output_dir, exist_ok=True)
    sample_path = os.path.join(output_dir, "sample_data.json")
    
    with open(sample_path, 'w', encoding='utf-8') as f:
        json.dump(sample_data, f, ensure_ascii=False, indent=2)
    
    print(f"示例数据已创建: {sample_path}")


def main():
    parser = argparse.ArgumentParser(description="LongLaMP数据集下载和处理工具")
    parser.add_argument("--task", type=str, default="all", 
                       choices=["all", "abstract_generation_user", "topic_writing_user", 
                               "product_review_user", "email_generation_user",
                               "product_review_rating_user", "movie_recommendation_user", 
                               "news_classification_user"],
                       help="要下载的任务")
    parser.add_argument("--output_dir", type=str, default="./dataset", 
                       help="输出目录")
    parser.add_argument("--create_sample", action="store_true", 
                       help="创建示例数据")
    
    args = parser.parse_args()
    
    if args.create_sample:
        create_sample_data(args.output_dir)
    
    if args.task == "all":
        download_all_longlamp_tasks(args.output_dir)
    else:
        download_longlamp_dataset(args.task, args.output_dir)


if __name__ == "__main__":
    main()

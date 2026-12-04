#!/usr/bin/env python3
"""
独立的评估脚本：计算推理结果与真实答案的ROUGE、METEOR等分数
以及生成文本的各种统计信息

用法示例：
python eval/evaluate_results.py \
  --results_path /opt/tiger/PLLM1.0/dataset/topic_writing_zero_shot_results.json \
  --output_path /opt/tiger/PLLM1.0/dataset/reports/topic_writing_zero_shotevaluation_report.json \
  --task topic_writing
"""

import argparse
import json
import os
import sys
from typing import List, Dict, Any
import numpy as np
from collections import Counter
import re


def make_json_serializable(obj):
    """将NumPy类型转换为JSON可序列化的Python类型"""
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: make_json_serializable(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [make_json_serializable(item) for item in obj]
    elif isinstance(obj, tuple):
        return tuple(make_json_serializable(item) for item in obj)
    else:
        return obj

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import evaluate
    from rouge_score import rouge_scorer
    from sacrebleu import BLEU
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    import nltk
    # 下载必要的NLTK数据
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        nltk.download('punkt')
    try:
        nltk.data.find('corpora/wordnet')
    except LookupError:
        nltk.download('wordnet')
except ImportError as e:
    print(f"请安装必要的依赖: pip install evaluate rouge-score sacrebleu nltk")
    print(f"错误: {e}")
    sys.exit(1)


def postprocess_text(preds: List[str], labels: List[str]) -> tuple:
    """后处理文本，去除首尾空格"""
    preds = [pred.strip() for pred in preds]
    labels = [[label.strip()] for label in labels]
    return preds, labels


def compute_rouge_scores(predictions: List[str], references: List[str]) -> Dict[str, float]:
    """计算ROUGE分数"""
    try:
        rouge_metric = evaluate.load('rouge')
        results = rouge_metric.compute(predictions=predictions, references=references)
        return {
            'rouge-1': results['rouge1'],
            'rouge-2': results['rouge2'], 
            'rouge-L': results['rougeL'],
            'rouge-Lsum': results['rougeLsum']
        }
    except Exception as e:
        print(f"ROUGE计算错误: {e}")
        return {'rouge-1': 0.0, 'rouge-2': 0.0, 'rouge-L': 0.0, 'rouge-Lsum': 0.0}


def compute_bleu_scores(predictions: List[str], references: List[str]) -> Dict[str, float]:
    """计算BLEU分数"""
    try:
        bleu_metric = evaluate.load("sacrebleu")
        results = bleu_metric.compute(predictions=predictions, references=references)
        return {'bleu': results['score']}
    except Exception as e:
        print(f"BLEU计算错误: {e}")
        return {'bleu': 0.0}


def compute_meteor_scores(predictions: List[str], references: List[str]) -> Dict[str, float]:
    """计算METEOR分数"""
    try:
        meteor_metric = evaluate.load('meteor')
        results = meteor_metric.compute(predictions=predictions, references=references)
        return {'meteor': results['meteor']}
    except Exception as e:
        print(f"METEOR计算错误: {e}")
        return {'meteor': 0.0}


def compute_text_statistics(texts: List[str]) -> Dict[str, Any]:
    """计算文本统计信息"""
    if not texts:
        return {}
    
    # 基本长度统计
    word_counts = [len(text.split()) for text in texts]
    char_counts = [len(text) for text in texts]
    
    # 句子数量（简单统计句号、问号、感叹号）
    sentence_counts = [len(re.findall(r'[.!?]+', text)) for text in texts]
    
    # 词汇统计
    all_words = []
    for text in texts:
        words = text.lower().split()
        all_words.extend(words)
    
    word_freq = Counter(all_words)
    
    # 计算平均值和标准差，并转换为Python原生类型
    avg_words_per_sentence = np.mean([wc/sc if sc > 0 else wc for wc, sc in zip(word_counts, sentence_counts)])
    
    stats = {
        'total_samples': int(len(texts)),
        'avg_word_count': float(np.mean(word_counts)),
        'std_word_count': float(np.std(word_counts)),
        'min_word_count': int(np.min(word_counts)),
        'max_word_count': int(np.max(word_counts)),
        'avg_char_count': float(np.mean(char_counts)),
        'std_char_count': float(np.std(char_counts)),
        'min_char_count': int(np.min(char_counts)),
        'max_char_count': int(np.max(char_counts)),
        'avg_sentence_count': float(np.mean(sentence_counts)),
        'std_sentence_count': float(np.std(sentence_counts)),
        'vocabulary_size': int(len(word_freq)),
        'most_common_words': [(word, int(count)) for word, count in word_freq.most_common(10)],
        'avg_words_per_sentence': float(avg_words_per_sentence)
    }
    
    return stats


def load_results(results_path: str) -> List[Dict]:
    """加载推理结果"""
    print(f"加载结果文件: {results_path}")
    
    with open(results_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 尝试解析JSON
    try:
        data = json.loads(content)
        if isinstance(data, list):
            return data
        elif isinstance(data, dict) and 'data' in data:
            return data['data']
        else:
            return [data]
    except json.JSONDecodeError:
        # 尝试按行解析JSONL
        results = []
        for line in content.strip().split('\n'):
            if line.strip():
                try:
                    results.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return results


def evaluate_results(results: List[Dict], task: str = "general") -> Dict[str, Any]:
    """评估推理结果"""
    print(f"开始评估 {len(results)} 个结果...")
    
    # 提取预测和真实答案
    predictions = []
    references = []
    generated_texts = []
    
    for result in results:
        # 处理不同的字段名
        pred = result.get('generated_answer', result.get('generated_text', result.get('prediction', '')))
        ref = result.get('ground_truth', result.get('output', result.get('reference', result.get('target', ''))))
        
        if pred and ref:
            predictions.append(pred)
            references.append(ref)
            generated_texts.append(pred)
    
    if not predictions:
        print("警告: 没有找到有效的预测-参考对")
        return {}
    
    print(f"有效样本数: {len(predictions)}")
    
    # 后处理文本
    predictions, references = postprocess_text(predictions, references)
    
    # 计算评估指标
    print("计算ROUGE分数...")
    rouge_scores = compute_rouge_scores(predictions, references)
    
    print("计算BLEU分数...")
    bleu_scores = compute_bleu_scores(predictions, references)
    
    print("计算METEOR分数...")
    meteor_scores = compute_meteor_scores(predictions, references)
    
    print("计算文本统计信息...")
    text_stats = compute_text_statistics(generated_texts)
    
    # 合并所有指标，确保所有数值都是JSON可序列化的
    evaluation_results = {
        'task': task,
        'total_samples': int(len(predictions)),
        'metrics': {
            **rouge_scores,
            **bleu_scores,
            **meteor_scores
        },
        'text_statistics': text_stats,
        'sample_results': {
            'predictions': predictions[:5],  # 保存前5个样本用于检查
            'references': references[:5]
        }
    }
    
    # 确保metrics中的值都是JSON可序列化的
    for key, value in evaluation_results['metrics'].items():
        if isinstance(value, (np.integer, np.floating)):
            evaluation_results['metrics'][key] = float(value)
        elif isinstance(value, np.ndarray):
            evaluation_results['metrics'][key] = value.tolist()
    
    return evaluation_results


def print_evaluation_report(results: Dict[str, Any]):
    """打印评估报告"""
    print("\n" + "="*60)
    print("📊 评估报告")
    print("="*60)
    
    print(f"任务类型: {results.get('task', 'unknown')}")
    print(f"样本数量: {results.get('total_samples', 0)}")
    
    print("\n📈 评估指标:")
    metrics = results.get('metrics', {})
    for metric, score in metrics.items():
        if isinstance(score, (int, float)):
            print(f"  {metric:12}: {score:.4f}")
        else:
            print(f"  {metric:12}: {score}")
    
    print("\n📝 文本统计:")
    stats = results.get('text_statistics', {})
    if stats:
        print(f"  平均词数: {stats.get('avg_word_count', 0):.2f} ± {stats.get('std_word_count', 0):.2f}")
        print(f"  平均字符数: {stats.get('avg_char_count', 0):.2f} ± {stats.get('std_char_count', 0):.2f}")
        print(f"  平均句子数: {stats.get('avg_sentence_count', 0):.2f} ± {stats.get('std_sentence_count', 0):.2f}")
        print(f"  词汇表大小: {stats.get('vocabulary_size', 0)}")
        print(f"  平均每句词数: {stats.get('avg_words_per_sentence', 0):.2f}")
        
        print(f"  词数范围: {stats.get('min_word_count', 0)} - {stats.get('max_word_count', 0)}")
        print(f"  字符数范围: {stats.get('min_char_count', 0)} - {stats.get('max_char_count', 0)}")
        
        print("\n🔤 高频词汇 (前10):")
        for word, count in stats.get('most_common_words', [])[:10]:
            print(f"    {word}: {count}")
    
    print("\n📋 样本预览:")
    sample_results = results.get('sample_results', {})
    predictions = sample_results.get('predictions', [])
    references = sample_results.get('references', [])
    
    for i, (pred, ref) in enumerate(zip(predictions, references)):
        print(f"\n样本 {i+1}:")
        print(f"  预测: {pred[:100]}{'...' if len(pred) > 100 else ''}")
        print(f"  参考: {ref[:100]}{'...' if len(ref) > 100 else ''}")


def main():
    parser = argparse.ArgumentParser(description="评估推理结果")
    parser.add_argument("--results_path", type=str, required=True, help="推理结果文件路径")
    parser.add_argument("--output_path", type=str, default="./evaluation_report.json", help="评估报告输出路径")
    parser.add_argument("--task", type=str, default="general", help="任务类型")
    parser.add_argument("--verbose", action="store_true", help="显示详细输出")
    
    args = parser.parse_args()
    
    try:
        # 加载结果
        results = load_results(args.results_path)
        if not results:
            print("错误: 无法加载结果文件或文件为空")
            return
        
        # 评估结果
        evaluation_results = evaluate_results(results, args.task)
        if not evaluation_results:
            print("错误: 评估失败")
            return
        
        # 保存评估报告
        os.makedirs(os.path.dirname(args.output_path) or ".", exist_ok=True)
        
        # 确保所有数据都是JSON可序列化的
        serializable_results = make_json_serializable(evaluation_results)
        
        with open(args.output_path, 'w', encoding='utf-8') as f:
            json.dump(serializable_results, f, ensure_ascii=False, indent=2)
        
        print(f"✅ 评估完成，报告已保存到: {args.output_path}")
        
        # 打印报告
        print_evaluation_report(evaluation_results)
        
    except Exception as e:
        print(f"❌ 评估失败: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        return


if __name__ == "__main__":
    main()
















# #!/usr/bin/env python3
# """
# 独立的评估脚本：计算推理结果与真实答案的ROUGE、METEOR等分数
# 以及生成文本的各种统计信息

# 用法示例：
# python eval/evaluate_results.py \
#   --results_path /path/to/inference_results.json \
#   --output_path /path/to/evaluation_report.json \
#   --task topic_writing
# """

# import argparse
# import json
# import os
# import sys
# from typing import List, Dict, Any
# import numpy as np
# from collections import Counter
# import re

# # 添加项目根目录到路径
# sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# try:
#     import evaluate
#     from rouge_score import rouge_scorer
#     from sacrebleu import BLEU
#     from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
#     import nltk
#     # 下载必要的NLTK数据
#     try:
#         nltk.data.find('tokenizers/punkt')
#     except LookupError:
#         nltk.download('punkt')
#     try:
#         nltk.data.find('corpora/wordnet')
#     except LookupError:
#         nltk.download('wordnet')
# except ImportError as e:
#     print(f"请安装必要的依赖: pip install evaluate rouge-score sacrebleu nltk")
#     print(f"错误: {e}")
#     sys.exit(1)


# def postprocess_text(preds: List[str], labels: List[str]) -> tuple:
#     """后处理文本，去除首尾空格"""
#     preds = [pred.strip() for pred in preds]
#     labels = [[label.strip()] for label in labels]
#     return preds, labels


# def compute_rouge_scores(predictions: List[str], references: List[str]) -> Dict[str, float]:
#     """计算ROUGE分数"""
#     try:
#         rouge_metric = evaluate.load('rouge')
#         results = rouge_metric.compute(predictions=predictions, references=references)
#         return {
#             'rouge-1': results['rouge1'],
#             'rouge-2': results['rouge2'], 
#             'rouge-L': results['rougeL'],
#             'rouge-Lsum': results['rougeLsum']
#         }
#     except Exception as e:
#         print(f"ROUGE计算错误: {e}")
#         return {'rouge-1': 0.0, 'rouge-2': 0.0, 'rouge-L': 0.0, 'rouge-Lsum': 0.0}


# def compute_bleu_scores(predictions: List[str], references: List[str]) -> Dict[str, float]:
#     """计算BLEU分数"""
#     try:
#         bleu_metric = evaluate.load("sacrebleu")
#         results = bleu_metric.compute(predictions=predictions, references=references)
#         return {'bleu': results['score']}
#     except Exception as e:
#         print(f"BLEU计算错误: {e}")
#         return {'bleu': 0.0}


# def compute_meteor_scores(predictions: List[str], references: List[str]) -> Dict[str, float]:
#     """计算METEOR分数"""
#     try:
#         meteor_metric = evaluate.load('meteor')
#         results = meteor_metric.compute(predictions=predictions, references=references)
#         return {'meteor': results['meteor']}
#     except Exception as e:
#         print(f"METEOR计算错误: {e}")
#         return {'meteor': 0.0}


# def compute_text_statistics(texts: List[str]) -> Dict[str, Any]:
#     """计算文本统计信息"""
#     if not texts:
#         return {}
    
#     # 基本长度统计
#     word_counts = [len(text.split()) for text in texts]
#     char_counts = [len(text) for text in texts]
    
#     # 句子数量（简单统计句号、问号、感叹号）
#     sentence_counts = [len(re.findall(r'[.!?]+', text)) for text in texts]
    
#     # 词汇统计
#     all_words = []
#     for text in texts:
#         words = text.lower().split()
#         all_words.extend(words)
    
#     word_freq = Counter(all_words)
    
#     stats = {
#         'total_samples': len(texts),
#         'avg_word_count': np.mean(word_counts),
#         'std_word_count': np.std(word_counts),
#         'min_word_count': np.min(word_counts),
#         'max_word_count': np.max(word_counts),
#         'avg_char_count': np.mean(char_counts),
#         'std_char_count': np.std(char_counts),
#         'min_char_count': np.min(char_counts),
#         'max_char_count': np.max(char_counts),
#         'avg_sentence_count': np.mean(sentence_counts),
#         'std_sentence_count': np.std(sentence_counts),
#         'vocabulary_size': len(word_freq),
#         'most_common_words': word_freq.most_common(10),
#         'avg_words_per_sentence': np.mean([wc/sc if sc > 0 else wc for wc, sc in zip(word_counts, sentence_counts)])
#     }
    
#     return stats


# def load_results(results_path: str) -> List[Dict]:
#     """加载推理结果"""
#     print(f"加载结果文件: {results_path}")
    
#     with open(results_path, 'r', encoding='utf-8') as f:
#         content = f.read()
    
#     # 尝试解析JSON
#     try:
#         data = json.loads(content)
#         if isinstance(data, list):
#             return data
#         elif isinstance(data, dict) and 'data' in data:
#             return data['data']
#         else:
#             return [data]
#     except json.JSONDecodeError:
#         # 尝试按行解析JSONL
#         results = []
#         for line in content.strip().split('\n'):
#             if line.strip():
#                 try:
#                     results.append(json.loads(line))
#                 except json.JSONDecodeError:
#                     continue
#         return results


# def evaluate_results(results: List[Dict], task: str = "general") -> Dict[str, Any]:
#     """评估推理结果"""
#     print(f"开始评估 {len(results)} 个结果...")
    
#     # 提取预测和真实答案
#     predictions = []
#     references = []
#     generated_texts = []
    
#     for result in results:
#         # 处理不同的字段名
#         pred = result.get('generated_answer', result.get('generated_text', result.get('prediction', '')))
#         ref = result.get('ground_truth', result.get('output', result.get('reference', result.get('target', ''))))
        
#         if pred and ref:
#             predictions.append(pred)
#             references.append(ref)
#             generated_texts.append(pred)
    
#     if not predictions:
#         print("警告: 没有找到有效的预测-参考对")
#         return {}
    
#     print(f"有效样本数: {len(predictions)}")
    
#     # 后处理文本
#     predictions, references = postprocess_text(predictions, references)
    
#     # 计算评估指标
#     print("计算ROUGE分数...")
#     rouge_scores = compute_rouge_scores(predictions, references)
    
#     print("计算BLEU分数...")
#     bleu_scores = compute_bleu_scores(predictions, references)
    
#     print("计算METEOR分数...")
#     meteor_scores = compute_meteor_scores(predictions, references)
    
#     print("计算文本统计信息...")
#     text_stats = compute_text_statistics(generated_texts)
    
#     # 合并所有指标
#     evaluation_results = {
#         'task': task,
#         'total_samples': len(predictions),
#         'metrics': {
#             **rouge_scores,
#             **bleu_scores,
#             **meteor_scores
#         },
#         'text_statistics': text_stats,
#         'sample_results': {
#             'predictions': predictions[:5],  # 保存前5个样本用于检查
#             'references': references[:5]
#         }
#     }
    
#     return evaluation_results


# def print_evaluation_report(results: Dict[str, Any]):
#     """打印评估报告"""
#     print("\n" + "="*60)
#     print("📊 评估报告")
#     print("="*60)
    
#     print(f"任务类型: {results.get('task', 'unknown')}")
#     print(f"样本数量: {results.get('total_samples', 0)}")
    
#     print("\n📈 评估指标:")
#     metrics = results.get('metrics', {})
#     for metric, score in metrics.items():
#         if isinstance(score, (int, float)):
#             print(f"  {metric:12}: {score:.4f}")
#         else:
#             print(f"  {metric:12}: {score}")
    
#     print("\n📝 文本统计:")
#     stats = results.get('text_statistics', {})
#     if stats:
#         print(f"  平均词数: {stats.get('avg_word_count', 0):.2f} ± {stats.get('std_word_count', 0):.2f}")
#         print(f"  平均字符数: {stats.get('avg_char_count', 0):.2f} ± {stats.get('std_char_count', 0):.2f}")
#         print(f"  平均句子数: {stats.get('avg_sentence_count', 0):.2f} ± {stats.get('std_sentence_count', 0):.2f}")
#         print(f"  词汇表大小: {stats.get('vocabulary_size', 0)}")
#         print(f"  平均每句词数: {stats.get('avg_words_per_sentence', 0):.2f}")
        
#         print(f"  词数范围: {stats.get('min_word_count', 0)} - {stats.get('max_word_count', 0)}")
#         print(f"  字符数范围: {stats.get('min_char_count', 0)} - {stats.get('max_char_count', 0)}")
        
#         print("\n🔤 高频词汇 (前10):")
#         for word, count in stats.get('most_common_words', [])[:10]:
#             print(f"    {word}: {count}")
    
#     print("\n📋 样本预览:")
#     sample_results = results.get('sample_results', {})
#     predictions = sample_results.get('predictions', [])
#     references = sample_results.get('references', [])
    
#     for i, (pred, ref) in enumerate(zip(predictions, references)):
#         print(f"\n样本 {i+1}:")
#         print(f"  预测: {pred[:100]}{'...' if len(pred) > 100 else ''}")
#         print(f"  参考: {ref[:100]}{'...' if len(ref) > 100 else ''}")


# def main():
#     parser = argparse.ArgumentParser(description="评估推理结果")
#     parser.add_argument("--results_path", type=str, required=True, help="推理结果文件路径")
#     parser.add_argument("--output_path", type=str, default="./evaluation_report.json", help="评估报告输出路径")
#     parser.add_argument("--task", type=str, default="general", help="任务类型")
#     parser.add_argument("--verbose", action="store_true", help="显示详细输出")
    
#     args = parser.parse_args()
    
#     try:
#         # 加载结果
#         results = load_results(args.results_path)
#         if not results:
#             print("错误: 无法加载结果文件或文件为空")
#             return
        
#         # 评估结果
#         evaluation_results = evaluate_results(results, args.task)
#         if not evaluation_results:
#             print("错误: 评估失败")
#             return
        
#         # 保存评估报告
#         os.makedirs(os.path.dirname(args.output_path) or ".", exist_ok=True)
#         with open(args.output_path, 'w', encoding='utf-8') as f:
#             json.dump(evaluation_results, f, ensure_ascii=False, indent=2)
        
#         print(f"✅ 评估完成，报告已保存到: {args.output_path}")
        
#         # 打印报告
#         print_evaluation_report(evaluation_results)
        
#     except Exception as e:
#         print(f"❌ 评估失败: {e}")
#         if args.verbose:
#             import traceback
#             traceback.print_exc()
#         return


# if __name__ == "__main__":
#     main()

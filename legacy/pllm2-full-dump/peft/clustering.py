#!/usr/bin/env python3
"""
聚类分析脚本
支持从k=1开始的聚类数量，使用K-means算法进行用户聚类
"""

import argparse
import json
import os
import sys
import time
import numpy as np
from typing import List, Dict, Any, Tuple
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm


class UserClustering:
    """用户聚类分析器"""
    
    def __init__(self, 
                 embedding_dir: str = "./embeddings",
                 output_dir: str = "./clustering_results"):
        
        self.embedding_dir = embedding_dir
        self.output_dir = output_dir
        
        print(f"🚀 初始化用户聚类分析器")
        print(f"  Embedding目录: {embedding_dir}")
        print(f"  输出目录: {output_dir}")
        
        # 加载embedding数据
        self.embeddings, self.user_ids, self.metadata = self.load_embeddings()
        
        print(f"✅ 聚类分析器初始化完成")
        print(f"  📊 用户数量: {len(self.user_ids)}")
        print(f"  📐 向量维度: {self.embeddings.shape[1]}")
    
    def load_embeddings(self) -> Tuple[np.ndarray, List[str], Dict]:
        """加载embedding数据"""
        print(f"📂 加载embedding数据: {self.embedding_dir}")
        
        # 加载embedding矩阵
        embeddings_path = os.path.join(self.embedding_dir, "user_embeddings.npy")
        if not os.path.exists(embeddings_path):
            raise FileNotFoundError(f"Embedding文件不存在: {embeddings_path}")
        
        embeddings = np.load(embeddings_path)
        
        # 加载用户ID列表
        user_ids_path = os.path.join(self.embedding_dir, "user_ids.json")
        if not os.path.exists(user_ids_path):
            raise FileNotFoundError(f"用户ID文件不存在: {user_ids_path}")
        
        with open(user_ids_path, 'r', encoding='utf-8') as f:
            user_ids = json.load(f)
        
        # 加载元数据
        metadata_path = os.path.join(self.embedding_dir, "metadata.json")
        metadata = {}
        if os.path.exists(metadata_path):
            with open(metadata_path, 'r', encoding='utf-8') as f:
                metadata = json.load(f)
        
        print(f"✅ 成功加载 {len(user_ids)} 个用户的embedding")
        return embeddings, user_ids, metadata
    
    def evaluate_clustering(self, embeddings: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
        """评估聚类质量"""
        metrics = {}
        
        # 计算轮廓系数
        if len(np.unique(labels)) > 1:
            metrics['silhouette_score'] = silhouette_score(embeddings, labels)
        else:
            metrics['silhouette_score'] = 0.0
        
        # 计算Calinski-Harabasz指数
        if len(np.unique(labels)) > 1:
            metrics['calinski_harabasz_score'] = calinski_harabasz_score(embeddings, labels)
        else:
            metrics['calinski_harabasz_score'] = 0.0
        
        # 计算Davies-Bouldin指数
        if len(np.unique(labels)) > 1:
            metrics['davies_bouldin_score'] = davies_bouldin_score(embeddings, labels)
        else:
            metrics['davies_bouldin_score'] = 0.0
        
        return metrics
    
    def perform_clustering(self, k_range: Tuple[int, int] = (1, 10)) -> Dict[int, Dict]:
        """执行聚类分析"""
        start_k, end_k = k_range
        print(f"🔄 开始聚类分析，k范围: {start_k} - {end_k}")
        
        clustering_results = {}
        
        for k in tqdm(range(start_k, end_k + 1), desc="Clustering"):
            print(f"\n📊 分析 k={k} 的聚类结果...")
            
            if k == 1:
                # k=1时，所有用户属于同一个聚类
                labels = np.zeros(len(self.user_ids), dtype=int)
                cluster_centers = np.mean(self.embeddings, axis=0, keepdims=True)
            else:
                # 使用K-means聚类
                kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
                labels = kmeans.fit_predict(self.embeddings)
                cluster_centers = kmeans.cluster_centers_
            
            # 评估聚类质量
            metrics = self.evaluate_clustering(self.embeddings, labels)
            
            # 统计每个聚类的用户数量
            cluster_counts = {}
            for cluster_id in range(k):
                cluster_counts[cluster_id] = int(np.sum(labels == cluster_id))
            
            # 保存结果
            clustering_results[k] = {
                'k': k,
                'labels': labels.tolist(),
                'cluster_centers': cluster_centers.tolist(),
                'cluster_counts': cluster_counts,
                'metrics': metrics,
                'user_assignments': {
                    user_id: int(label) for user_id, label in zip(self.user_ids, labels)
                }
            }
            
            print(f"  ✅ k={k}: 轮廓系数={metrics['silhouette_score']:.3f}, "
                  f"CH指数={metrics['calinski_harabasz_score']:.1f}, "
                  f"DB指数={metrics['davies_bouldin_score']:.3f}")
            print(f"  📊 聚类分布: {cluster_counts}")
        
        return clustering_results
    
    def save_clustering_results(self, clustering_results: Dict[int, Dict]):
        """保存聚类结果"""
        os.makedirs(self.output_dir, exist_ok=True)
        
        # 保存所有聚类结果
        for k, result in clustering_results.items():
            result_path = os.path.join(self.output_dir, f"cluster_info_k{k}_kmeans.json")
            with open(result_path, 'w', encoding='utf-8') as f:
                json.dump(result, f, ensure_ascii=False, indent=2)
        
        # 保存聚类评估报告
        evaluation_report = {
            'clustering_results': clustering_results,
            'metadata': self.metadata,
            'evaluation_summary': self.generate_evaluation_summary(clustering_results)
        }
        
        report_path = os.path.join(self.output_dir, "clustering_evaluation_report.json")
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(evaluation_report, f, ensure_ascii=False, indent=2)
        
        # 生成可视化图表
        self.generate_visualizations(clustering_results)
        
        print(f"💾 聚类结果已保存:")
        print(f"  📁 输出目录: {self.output_dir}")
        print(f"  📊 聚类数量: {len(clustering_results)}")
        print(f"  📄 文件列表:")
        for k in clustering_results.keys():
            print(f"    - cluster_info_k{k}_kmeans.json: k={k}的聚类结果")
        print(f"    - clustering_evaluation_report.json: 评估报告")
        print(f"    - clustering_visualization.png: 可视化图表")
    
    def generate_evaluation_summary(self, clustering_results: Dict[int, Dict]) -> Dict:
        """生成评估摘要"""
        summary = {
            'best_k_by_silhouette': max(clustering_results.keys(), 
                                      key=lambda k: clustering_results[k]['metrics']['silhouette_score']),
            'best_k_by_calinski_harabasz': max(clustering_results.keys(), 
                                             key=lambda k: clustering_results[k]['metrics']['calinski_harabasz_score']),
            'best_k_by_davies_bouldin': min(clustering_results.keys(), 
                                          key=lambda k: clustering_results[k]['metrics']['davies_bouldin_score']),
            'metrics_comparison': {}
        }
        
        # 比较不同k值的指标
        for k, result in clustering_results.items():
            summary['metrics_comparison'][k] = {
                'silhouette_score': result['metrics']['silhouette_score'],
                'calinski_harabasz_score': result['metrics']['calinski_harabasz_score'],
                'davies_bouldin_score': result['metrics']['davies_bouldin_score']
            }
        
        return summary
    
    def generate_visualizations(self, clustering_results: Dict[int, Dict]):
        """生成可视化图表"""
        try:
            # 设置图表样式
            plt.style.use('seaborn-v0_8')
            fig, axes = plt.subplots(2, 2, figsize=(15, 12))
            fig.suptitle('用户聚类分析结果', fontsize=16, fontweight='bold')
            
            # 提取指标数据
            k_values = list(clustering_results.keys())
            silhouette_scores = [clustering_results[k]['metrics']['silhouette_score'] for k in k_values]
            ch_scores = [clustering_results[k]['metrics']['calinski_harabasz_score'] for k in k_values]
            db_scores = [clustering_results[k]['metrics']['davies_bouldin_score'] for k in k_values]
            
            # 1. 轮廓系数
            axes[0, 0].plot(k_values, silhouette_scores, 'bo-', linewidth=2, markersize=8)
            axes[0, 0].set_title('轮廓系数 (Silhouette Score)', fontweight='bold')
            axes[0, 0].set_xlabel('聚类数量 k')
            axes[0, 0].set_ylabel('轮廓系数')
            axes[0, 0].grid(True, alpha=0.3)
            
            # 2. Calinski-Harabasz指数
            axes[0, 1].plot(k_values, ch_scores, 'ro-', linewidth=2, markersize=8)
            axes[0, 1].set_title('Calinski-Harabasz指数', fontweight='bold')
            axes[0, 1].set_xlabel('聚类数量 k')
            axes[0, 1].set_ylabel('CH指数')
            axes[0, 1].grid(True, alpha=0.3)
            
            # 3. Davies-Bouldin指数
            axes[1, 0].plot(k_values, db_scores, 'go-', linewidth=2, markersize=8)
            axes[1, 0].set_title('Davies-Bouldin指数', fontweight='bold')
            axes[1, 0].set_xlabel('聚类数量 k')
            axes[1, 0].set_ylabel('DB指数')
            axes[1, 0].grid(True, alpha=0.3)
            
            # 4. 聚类分布
            cluster_counts_data = []
            for k in k_values:
                counts = list(clustering_results[k]['cluster_counts'].values())
                cluster_counts_data.append(counts)
            
            # 创建聚类分布热力图
            max_clusters = max(k_values)
            heatmap_data = np.zeros((len(k_values), max_clusters))
            for i, k in enumerate(k_values):
                counts = [clustering_results[k]['cluster_counts'].get(j, 0) for j in range(max_clusters)]
                heatmap_data[i, :k] = counts[:k]
            
            im = axes[1, 1].imshow(heatmap_data, cmap='YlOrRd', aspect='auto')
            axes[1, 1].set_title('聚类分布热力图', fontweight='bold')
            axes[1, 1].set_xlabel('聚类ID')
            axes[1, 1].set_ylabel('聚类数量 k')
            axes[1, 1].set_yticks(range(len(k_values)))
            axes[1, 1].set_yticklabels(k_values)
            
            # 添加颜色条
            plt.colorbar(im, ax=axes[1, 1])
            
            plt.tight_layout()
            
            # 保存图表
            viz_path = os.path.join(self.output_dir, "clustering_visualization.png")
            plt.savefig(viz_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            print(f"📊 可视化图表已保存: {viz_path}")
            
        except Exception as e:
            print(f"⚠️ 可视化生成失败: {e}")
    
    def recommend_best_k(self, clustering_results: Dict[int, Dict]) -> int:
        """推荐最佳聚类数量"""
        print(f"\n🎯 聚类数量推荐:")
        
        # 基于轮廓系数推荐
        best_silhouette_k = max(clustering_results.keys(), 
                              key=lambda k: clustering_results[k]['metrics']['silhouette_score'])
        best_silhouette_score = clustering_results[best_silhouette_k]['metrics']['silhouette_score']
        
        # 基于Calinski-Harabasz指数推荐
        best_ch_k = max(clustering_results.keys(), 
                       key=lambda k: clustering_results[k]['metrics']['calinski_harabasz_score'])
        best_ch_score = clustering_results[best_ch_k]['metrics']['calinski_harabasz_score']
        
        # 基于Davies-Bouldin指数推荐
        best_db_k = min(clustering_results.keys(), 
                       key=lambda k: clustering_results[k]['metrics']['davies_bouldin_score'])
        best_db_score = clustering_results[best_db_k]['metrics']['davies_bouldin_score']
        
        print(f"  📊 轮廓系数最佳: k={best_silhouette_k} (分数: {best_silhouette_score:.3f})")
        print(f"  📊 CH指数最佳: k={best_ch_k} (分数: {best_ch_score:.1f})")
        print(f"  📊 DB指数最佳: k={best_db_k} (分数: {best_db_score:.3f})")
        
        # 综合推荐（简单投票）
        recommendations = [best_silhouette_k, best_ch_k, best_db_k]
        from collections import Counter
        vote_counts = Counter(recommendations)
        recommended_k = vote_counts.most_common(1)[0][0]
        
        print(f"  🎯 综合推荐: k={recommended_k}")
        
        return recommended_k


def main():
    parser = argparse.ArgumentParser(description='用户聚类分析')
    parser.add_argument('--embedding_dir', type=str, default='./embeddings',
                       help='embedding数据目录')
    parser.add_argument('--output_dir', type=str, default='./clustering_results',
                       help='聚类结果输出目录')
    parser.add_argument('--k_range', type=str, default='1-10',
                       help='聚类数量范围，格式: start-end (如: 1-10)')
    
    args = parser.parse_args()
    
    # 解析k范围
    try:
        start_k, end_k = map(int, args.k_range.split('-'))
        k_range = (start_k, end_k)
    except ValueError:
        print("❌ k_range格式错误，请使用格式: start-end (如: 1-10)")
        return
    
    try:
        # 初始化聚类分析器
        clustering = UserClustering(
            embedding_dir=args.embedding_dir,
            output_dir=args.output_dir
        )
        
        # 执行聚类分析
        clustering_results = clustering.perform_clustering(k_range)
        
        # 保存结果
        clustering.save_clustering_results(clustering_results)
        
        # 推荐最佳k值
        recommended_k = clustering.recommend_best_k(clustering_results)
        
        print(f"\n✅ 聚类分析完成!")
        print(f"📁 结果保存到: {args.output_dir}")
        print(f"🎯 推荐聚类数量: k={recommended_k}")
        
    except Exception as e:
        print(f"❌ 聚类分析失败: {e}")
        raise


if __name__ == "__main__":
    main()

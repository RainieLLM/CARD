#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import os
import argparse
from typing import List, Dict, Any, Tuple
from collections import Counter

import numpy as np
from tqdm import tqdm

from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.manifold import TSNE

import matplotlib.pyplot as plt


class ClusteringAnalyzer:
    def __init__(self):
        self.results = {}

    # ----------------------------------------------------------------------
    # 工具: 类型转换，方便 json 序列化
    # ----------------------------------------------------------------------
    @staticmethod
    def convert_numpy_types(obj):
        if isinstance(obj, (np.integer, np.int32, np.int64, np.int16, np.int8)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float32, np.float64, np.float16)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {str(k): ClusteringAnalyzer.convert_numpy_types(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [ClusteringAnalyzer.convert_numpy_types(item) for item in obj]
        elif isinstance(obj, (np.bool_, bool)):
            return bool(obj)
        elif isinstance(obj, tuple):
            return tuple(ClusteringAnalyzer.convert_numpy_types(item) for item in obj)
        elif obj is None:
            return None
        else:
            return obj

    # ----------------------------------------------------------------------
    # 加载 embedding
    # ----------------------------------------------------------------------
    def load_embeddings(self, embedding_dir: str) -> Tuple[np.ndarray, List[str]]:
        print(f"从 {embedding_dir} 加载 embedding...")

        embedding_file = os.path.join(embedding_dir, "embeddings.npy")
        if not os.path.exists(embedding_file):
            raise FileNotFoundError(f"Embedding 文件不存在: {embedding_file}")

        embeddings = np.load(embedding_file)
        print(f"加载 embedding，形状: {embeddings.shape}")

        user_ids_file = os.path.join(embedding_dir, "user_ids.json")
        if not os.path.exists(user_ids_file):
            raise FileNotFoundError(f"用户 ID 文件不存在: {user_ids_file}")

        with open(user_ids_file, "r", encoding="utf-8") as f:
            user_ids = json.load(f)

        print(f"加载用户 ID，数量: {len(user_ids)}")
        return embeddings, user_ids

    # ----------------------------------------------------------------------
    # t-SNE: 自动选 perplexity + 只算一次
    # ----------------------------------------------------------------------
    @staticmethod
    def _choose_tsne_perplexity(n_samples: int, requested: int) -> int:
        """
        perplexity 必须 < n_samples。
        经验值：尽量 <= 30，同时避免过大导致报错。
        """
        if n_samples <= 2:
            return 1
        upper = max(1, n_samples - 1)
        # 常用上限 30；同时给小样本留安全边界
        safe = min(requested, 30, upper)
        # 小样本时再压一压
        if n_samples < 50:
            safe = min(safe, max(2, (n_samples - 1) // 3))
        return max(1, safe)

    def compute_tsne_2d(
        self,
        embeddings: np.ndarray,
        tsne_perplexity: int = 30,
        tsne_iter: int = 1000,
        tsne_seed: int = 42,
        tsne_metric: str = "euclidean",
    ) -> np.ndarray:
        n = embeddings.shape[0]
        perp = self._choose_tsne_perplexity(n, tsne_perplexity)
        print(f"\n=== 计算 t-SNE 2D 坐标 ===")
        print(f"样本数: {n}, perplexity: {perp}, iter: {tsne_iter}, seed: {tsne_seed}, metric: {tsne_metric}")

        tsne = TSNE(
            n_components=2,
            perplexity=perp,
            max_iter=tsne_iter,
            random_state=tsne_seed,
            init="pca",
            learning_rate="auto",
            metric=tsne_metric,
        )
        z = tsne.fit_transform(embeddings)
        return z

    # ----------------------------------------------------------------------
    # 画图: 只散点图（按 label 上色）
    # ----------------------------------------------------------------------
    @staticmethod
    def plot_tsne_scatter(
        z2d: np.ndarray,
        labels: np.ndarray,
        title: str,
        out_path: str,
        point_size: int = 8,
        alpha: float = 0.85,
    ):
        os.makedirs(os.path.dirname(out_path), exist_ok=True)

        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(111)

        labels = np.asarray(labels)

        # DBSCAN 的噪音点 label=-1，单独画一层
        noise_mask = (labels == -1)
        main_mask = ~noise_mask

        if np.any(main_mask):
            ax.scatter(
                z2d[main_mask, 0],
                z2d[main_mask, 1],
                c=labels[main_mask],
                s=point_size,
                alpha=alpha,
            )

        if np.any(noise_mask):
            ax.scatter(
                z2d[noise_mask, 0],
                z2d[noise_mask, 1],
                s=point_size,
                alpha=alpha,
            )

        ax.set_title(title)
        ax.set_xlabel("t-SNE-1")
        ax.set_ylabel("t-SNE-2")

        plt.tight_layout()
        plt.savefig(out_path, dpi=200)
        plt.close(fig)

    # ----------------------------------------------------------------------
    # 1. 尝试不同 K
    # ----------------------------------------------------------------------
    def try_different_k_values(
        self,
        embeddings: np.ndarray,
        k_range: List[int] = None
    ) -> Dict[int, Dict[str, Any]]:
        if k_range is None:
            k_range = list(range(2, 21, 5))

        print(f"尝试 K 值范围: {k_range}")
        results: Dict[int, Dict[str, Any]] = {}

        for k in tqdm(k_range, desc="测试不同 K 值"):
            try:
                kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
                cluster_labels = kmeans.fit_predict(embeddings)

                if k == 1:
                    silhouette = None
                    calinski = None
                    davies = None
                    cluster_sizes = Counter(cluster_labels)
                    size_std = 0.0
                    print("K= 1: 单一聚类，跳过内部指标计算")
                else:
                    silhouette = float(silhouette_score(embeddings, cluster_labels))
                    calinski = float(calinski_harabasz_score(embeddings, cluster_labels))
                    davies = float(davies_bouldin_score(embeddings, cluster_labels))
                    cluster_sizes = Counter(cluster_labels)
                    size_std = float(np.std(list(cluster_sizes.values())))
                    print(
                        f"K={k:2d}: "
                        f"Silhouette={silhouette:.4f}, "
                        f"Calinski={calinski:.2f}, "
                        f"Davies={davies:.4f}, "
                        f"Size_std={size_std:.1f}"
                    )

                results[k] = {
                    "silhouette_score": silhouette,
                    "calinski_score": calinski,
                    "davies_score": davies,
                    "inertia": float(kmeans.inertia_),
                    "cluster_sizes": dict(cluster_sizes),
                    "size_std": float(size_std),
                    "labels": cluster_labels.tolist(),
                    "cluster_centers": kmeans.cluster_centers_.tolist(),
                }

            except Exception as e:
                print(f"K={k} 计算失败: {e}")
                results[k] = {"error": str(e)}

        return results

    # ----------------------------------------------------------------------
    # 2. 在推荐的 K 上尝试不同聚类方法
    # ----------------------------------------------------------------------
    def try_different_clustering_methods(
        self,
        embeddings: np.ndarray,
        k: int
    ) -> Dict[str, Dict[str, Any]]:
        print(f"对 K={k} 尝试不同聚类方法...")

        methods: Dict[str, Dict[str, Any]] = {}

        # 1) KMeans
        try:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            kmeans_labels = kmeans.fit_predict(embeddings)

            if k == 1:
                kmeans_silhouette = None
            else:
                kmeans_silhouette = float(silhouette_score(embeddings, kmeans_labels))

            methods["kmeans"] = {
                "labels": kmeans_labels.tolist(),
                "silhouette": kmeans_silhouette,
                "inertia": float(kmeans.inertia_),
                "cluster_centers": kmeans.cluster_centers_.tolist(),
            }
            print(f"K-means: Silhouette={kmeans_silhouette}")
        except Exception as e:
            print(f"K-means 失败: {e}")

        # 2) Agglomerative
        if k > 1:
            try:
                agg = AgglomerativeClustering(n_clusters=k)
                agg_labels = agg.fit_predict(embeddings)
                agg_silhouette = float(silhouette_score(embeddings, agg_labels))
                methods["agglomerative"] = {
                    "labels": agg_labels.tolist(),
                    "silhouette": agg_silhouette,
                }
                print(f"Agglomerative: Silhouette={agg_silhouette:.4f}")
            except Exception as e:
                print(f"Agglomerative 失败: {e}")
        else:
            print("Agglomerative 不支持 K=1，跳过。")

        # 3) DBSCAN
        try:
            dbscan = DBSCAN(eps=0.5, min_samples=5)
            dbscan_labels = dbscan.fit_predict(embeddings)

            n_clusters_dbscan = len(set(dbscan_labels)) - (1 if -1 in dbscan_labels else 0)
            if n_clusters_dbscan > 1:
                dbscan_silhouette = float(silhouette_score(embeddings, dbscan_labels))
                print(f"DBSCAN: Silhouette={dbscan_silhouette:.4f}, Clusters={n_clusters_dbscan}")
            else:
                dbscan_silhouette = None
                print("DBSCAN: 有效聚类数 <= 1，跳过 Silhouette。")

            methods["dbscan"] = {
                "labels": dbscan_labels.tolist(),
                "silhouette": dbscan_silhouette,
                "n_clusters": n_clusters_dbscan,
            }
        except Exception as e:
            print(f"DBSCAN 失败: {e}")

        return methods

    # ----------------------------------------------------------------------
    # 3. 根据内部指标选最佳 K
    # ----------------------------------------------------------------------
    def find_optimal_k(
        self,
        k_results: Dict[int, Dict[str, Any]]
    ) -> Dict[str, Any]:
        print("\n=== 寻找最优 K 值 ===")

        valid_results = {
            k: v for k, v in k_results.items()
            if "error" not in v and v.get("silhouette_score") is not None
        }

        if not valid_results:
            print("没有可用于选择最优 K 的有效聚类结果，默认推荐 K=1。")
            return {
                "recommended_k": 1,
                "best_silhouette_k": None,
                "best_calinski_k": None,
                "best_davies_k": None,
            }

        silhouette_scores = [(k, v["silhouette_score"]) for k, v in valid_results.items()]
        calinski_scores = [(k, v["calinski_score"]) for k, v in valid_results.items()]
        davies_scores = [(k, v["davies_score"]) for k, v in valid_results.items()]

        best_silhouette_k = max(silhouette_scores, key=lambda x: x[1])
        best_calinski_k = max(calinski_scores, key=lambda x: x[1])
        best_davies_k = min(davies_scores, key=lambda x: x[1])

        print(f"按 Silhouette Score 最优 K: {best_silhouette_k[0]} (分数: {best_silhouette_k[1]:.4f})")
        print(f"按 Calinski Score 最优 K: {best_calinski_k[0]} (分数: {best_calinski_k[1]:.2f})")
        print(f"按 Davies Score 最优 K: {best_davies_k[0]} (分数: {best_davies_k[1]:.4f})")

        recommended_k = best_silhouette_k[0]

        return {
            "recommended_k": recommended_k,
            "best_silhouette_k": (best_silhouette_k[0], float(best_silhouette_k[1])),
            "best_calinski_k": (best_calinski_k[0], float(best_calinski_k[1])),
            "best_davies_k": (best_davies_k[0], float(best_davies_k[1])),
        }

    # ----------------------------------------------------------------------
    # 4. 保存 cluster_info
    # ----------------------------------------------------------------------
    def save_cluster_info(
        self,
        embeddings: np.ndarray,
        labels: np.ndarray,
        user_ids: List[str],
        k: int,
        method: str,
        output_dir: str,
    ) -> Dict[str, Any]:
        print(f"保存 K={k} 的 {method} 聚类结果...")

        clusters: Dict[int, List[str]] = {}
        for i, label in enumerate(labels):
            clusters.setdefault(int(label), []).append(user_ids[i])

        cluster_centers: List[List[float]] = []
        unique_labels = sorted(set(labels))

        for cid in unique_labels:
            mask = (labels == cid)
            cluster_points = embeddings[mask]
            if len(cluster_points) > 0:
                center = np.mean(cluster_points, axis=0)
                cluster_centers.append(center.tolist())
            else:
                cluster_centers.append([0.0] * embeddings.shape[1])

        cluster_info = {
            "n_clusters": int(k),
            "clustering_method": method,
            "clusters": {str(i): users for i, users in clusters.items()},
            "cluster_centers": cluster_centers,
            "embedding_model": "from_embeddings",
        }

        cluster_info = self.convert_numpy_types(cluster_info)

        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, f"cluster_info_k{k}_{method}.json")
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(cluster_info, f, indent=2, ensure_ascii=False)

        print(f"聚类信息已保存到: {output_path}")

        print(f"\n聚类统计 (K={k}, 方法={method}):")
        for cluster_id, users in clusters.items():
            print(f"  聚类 {cluster_id}: {len(users)} 个用户")

        return cluster_info

    # ----------------------------------------------------------------------
    # 5. 主流程：算 + 选 K + 保存 JSON + t-SNE散点图
    # ----------------------------------------------------------------------
    def run_clustering_analysis(
        self,
        embedding_dir: str,
        output_dir: str,
        k_range: List[int] = None,
        tsne_perplexity: int = 30,
        tsne_iter: int = 1000,
        tsne_seed: int = 42,
        tsne_metric: str = "euclidean",
        point_size: int = 8,
    ):
        print("开始聚类分析...")

        os.makedirs(output_dir, exist_ok=True)
        plot_dir = os.path.join(output_dir, "tsne_plots")
        os.makedirs(plot_dir, exist_ok=True)

        # 1) 加载 embedding
        embeddings, user_ids = self.load_embeddings(embedding_dir)

        # 2) t-SNE 2D（只算一次）
        z2d = self.compute_tsne_2d(
            embeddings=embeddings,
            tsne_perplexity=tsne_perplexity,
            tsne_iter=tsne_iter,
            tsne_seed=tsne_seed,
            tsne_metric=tsne_metric,
        )

        # 3) 尝试不同 K（KMeans）
        print("\n=== 尝试不同 K 值 ===")
        k_results = self.try_different_k_values(embeddings, k_range)

        # 3.1) 对每个 K 的 KMeans 画图
        print("\n=== 保存每个 KMeans(K) 的 t-SNE 散点图 ===")
        for k in k_range:
            kr = k_results.get(k, {})
            if "error" in kr:
                continue
            if "labels" not in kr:
                continue
            labels = np.array(kr["labels"], dtype=int)
            out_path = os.path.join(plot_dir, f"tsne_k{k}_kmeans.png")
            title = f"t-SNE scatter | KMeans | k={k}"
            self.plot_tsne_scatter(z2d, labels, title, out_path, point_size=point_size)

        # ----- 单簇模式：k_range=[1] -----
        if len(k_range) == 1 and k_range[0] == 1:
            print("\n⚙️ 检测到 k_range=[1]，进入『单簇模式』（one big cluster）...")
            kmeans = KMeans(n_clusters=1, random_state=42, n_init=10)
            labels = kmeans.fit_predict(embeddings)

            # 保存单簇结果
            self.save_cluster_info(
                embeddings=embeddings,
                labels=labels,
                user_ids=user_ids,
                k=1,
                method="kmeans",
                output_dir=output_dir,
            )

            # 保存整体结果
            clustering_methods = {
                "kmeans": {
                    "labels": labels.tolist(),
                    "silhouette": None,
                    "inertia": float(kmeans.inertia_),
                    "cluster_centers": kmeans.cluster_centers_.tolist(),
                }
            }

            results = {
                "optimal_k": {
                    "recommended_k": 1,
                    "best_silhouette_k": None,
                    "best_calinski_k": None,
                    "best_davies_k": None,
                },
                "k_results": self.convert_numpy_types(k_results),
                "clustering_methods": self.convert_numpy_types(clustering_methods),
                "best_method": "kmeans",
                "best_silhouette": None,
                "recommended_k": 1,
            }

            results = self.convert_numpy_types(results)
            results_path = os.path.join(output_dir, "clustering_results.json")
            with open(results_path, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2, ensure_ascii=False)

            print(f"\n单簇聚类完成！结果保存在: {output_dir}")
            print(f"t-SNE 图保存在: {plot_dir}")
            return results

        # ----- 正常多 K 流程 -----

        # 4) 选择最优 K
        optimal_k = self.find_optimal_k(k_results)
        if not optimal_k:
            print("未找到最优 K 值")
            return None

        recommended_k = optimal_k["recommended_k"]
        print(f"\n推荐 K 值: {recommended_k}")

        # 5) 在推荐 K 上尝试不同聚类方法
        print(f"\n=== 对 K={recommended_k} 尝试不同聚类方法 ===")
        clustering_methods = self.try_different_clustering_methods(embeddings, recommended_k)

        # 5.1) 对每个方法画图
        print("\n=== 保存每个聚类方法的 t-SNE 散点图 ===")
        for method_name, method_results in clustering_methods.items():
            if "labels" not in method_results:
                continue
            labels = np.array(method_results["labels"], dtype=int)
            out_path = os.path.join(plot_dir, f"tsne_k{recommended_k}_{method_name}.png")

            if method_name == "dbscan":
                ncl = method_results.get("n_clusters", None)
                title = f"t-SNE scatter | DBSCAN | k(auto)={ncl}"
            else:
                title = f"t-SNE scatter | {method_name} | k={recommended_k}"

            self.plot_tsne_scatter(z2d, labels, title, out_path, point_size=point_size)

        # 6) 选最佳聚类方法（按 silhouette），跳过 None
        best_method = None
        best_silhouette = -1.0

        for method_name, method_results in clustering_methods.items():
            sil = method_results.get("silhouette", None)
            if sil is None:
                continue
            if sil > best_silhouette:
                best_silhouette = sil
                best_method = method_name

        print(f"\n最佳聚类方法: {best_method}")
        print(f"最佳 Silhouette 分数: {best_silhouette}")

        # 7) 保存 cluster_info（所有方法都保存）
        print("\n✅ 保存所有聚类方法的 cluster_info...")
        for method_name, method_results in clustering_methods.items():
            labels = np.array(method_results["labels"])

            if method_name == "dbscan":
                n_clusters_method = method_results.get("n_clusters", len(set(labels)))
            else:
                n_clusters_method = recommended_k

            self.save_cluster_info(
                embeddings=embeddings,
                labels=labels,
                user_ids=user_ids,
                k=n_clusters_method,
                method=method_name,
                output_dir=output_dir,
            )

        # 8) 保存整体结果
        clustering_methods_clean = self.convert_numpy_types(clustering_methods)
        k_results_clean = self.convert_numpy_types(k_results)
        optimal_k_clean = self.convert_numpy_types(optimal_k)

        results = {
            "optimal_k": optimal_k_clean,
            "k_results": k_results_clean,
            "clustering_methods": clustering_methods_clean,
            "best_method": best_method,
            "best_silhouette": best_silhouette,
            "recommended_k": recommended_k,
            "tsne_plots_dir": plot_dir,
        }

        results = self.convert_numpy_types(results)
        results_path = os.path.join(output_dir, "clustering_results.json")
        with open(results_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        print(f"\n聚类分析完成！结果保存在: {output_dir}")
        print(f"t-SNE 图保存在: {plot_dir}")
        return results


def main():
    parser = argparse.ArgumentParser(description="第二步：聚类分析 + t-SNE散点图（仅散点）")
    parser.add_argument(
        "--embedding_dir",
        type=str,
        required=True,
        help="embedding 目录路径 (包含 embeddings.npy 和 user_ids.json)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./clustering_results",
        help="输出目录",
    )
    parser.add_argument(
        "--k_range",
        type=str,
        default="2-15-1",
        help="K 值范围，格式: start-end-step (例如: 1-1-1 表示只做一个大 cluster)",
    )

    # t-SNE 参数
    parser.add_argument("--tsne_perplexity", type=int, default=30, help="t-SNE perplexity（会自动按样本数修正）")
    parser.add_argument("--tsne_iter", type=int, default=1000, help="t-SNE 迭代次数")
    parser.add_argument("--tsne_seed", type=int, default=42, help="t-SNE random seed")
    parser.add_argument("--tsne_metric", type=str, default="euclidean", help="t-SNE metric (euclidean/cosine/...)")
    parser.add_argument("--point_size", type=int, default=8, help="散点大小")

    args = parser.parse_args()

    k_parts = args.k_range.split("-")
    if len(k_parts) == 2:
        k_start, k_end = map(int, k_parts)
        k_step = 1
    elif len(k_parts) == 3:
        k_start, k_end, k_step = map(int, k_parts)
    else:
        raise ValueError("k_range 格式错误，应为 'start-end' 或 'start-end-step'")

    k_range = list(range(k_start, k_end + 1, k_step))

    analyzer = ClusteringAnalyzer()
    results = analyzer.run_clustering_analysis(
        embedding_dir=args.embedding_dir,
        output_dir=args.output_dir,
        k_range=k_range,
        tsne_perplexity=args.tsne_perplexity,
        tsne_iter=args.tsne_iter,
        tsne_seed=args.tsne_seed,
        tsne_metric=args.tsne_metric,
        point_size=args.point_size,
    )

    if results:
        print("\n=== 聚类分析建议 ===")
        print(f"推荐 K 值: {results['recommended_k']}")
        print(f"最佳聚类方法: {results['best_method']}")
        print(f"预期 Silhouette 分数: {results['best_silhouette']}")
        print(f"t-SNE 图目录: {results.get('tsne_plots_dir')}")


if __name__ == "__main__":
    main()

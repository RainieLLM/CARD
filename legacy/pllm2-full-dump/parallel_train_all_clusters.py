#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
parallel_train_all_clusters_lamp7.py
8张H100并行训练CARD（LaMP-7 版本）

约定：
- 每个 cluster 有一个独立的 preference 文件：
    {preference_dir}/preference_cluster_{cluster_id}.json
  文件内容是 DPO 风格的偏好数据（xn / y1n / y2n / in / cluster / target_idx）

示例：

  python /opt/tiger/PLLM2.0/parallel_train_all_clusters.py \
    --preference-dir /opt/tiger/PLLM2.0/preference_lamp7_k5 \
    --base-lora-dir /opt/tiger/PLLM2.0/cluster_loras_lamp7_k5 \
    --output-dir /opt/tiger/PLLM2.0/card_models_lamp7 \
    --base-model Qwen/Qwen3-8B \
    --num-clusters 5 \
    --num-gpus 8
"""
import subprocess
import os
import time
import threading
from datetime import datetime
from queue import Queue, Empty


def train_cluster_on_gpu(cluster_id, gpu_id, result_queue, log_queue,
                        preference_dir, base_lora_dir, output_dir, base_model):
    """在指定GPU上训练指定cluster"""
    start_time = time.time()
    prefix = f"GPU{gpu_id}:C{cluster_id}"
    
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["PYTHONUNBUFFERED"] = "1"
    
    # ✅ 每个 cluster 读取独立 preference 文件（LaMP-7）
    preference_file = os.path.join(preference_dir, f"preference_cluster_{cluster_id}.json")
    
    if not os.path.exists(preference_file):
        log_queue.put(f"[{prefix}] ❌ 文件不存在: {preference_file}")
        result_queue.put(("failed", cluster_id, gpu_id, 0))
        return
    
    cmd = [
        "python",
        "-u",
        "train_card_user_vectors.py",
        "--preference-data",
        preference_file,
        "--cluster-lora-path",
        f"{base_lora_dir}/cluster_{cluster_id}",
        "--base-model",
        base_model,
        "--output-dir",
        f"{output_dir}/cluster_{cluster_id}",
        "--projection-dim",
        "256",
        "--epochs",
        "2",
        "--batch-size",
        "4",
        "--learning-rate",
        "1e-4",
        "--beta",
        "1.0",
        "--top-k",
        "100",
        "--max-length",
        "2048",
        "--max-pairs-per-user",
        "10",
    ]
    
    log_queue.put(f"[{prefix}] 🚀 启动...")
    
    process = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    
    try:
        for line in iter(process.stdout.readline, ""):
            if not line:
                break
            log_queue.put(f"[{prefix}] {line.rstrip()}")
    except Exception as e:
        log_queue.put(f"[{prefix}] ⚠️ 读取日志出错: {e}")
    finally:
        if process.stdout:
            process.stdout.close()
    
    return_code = process.wait()
    duration = time.time() - start_time
    
    if return_code == 0:
        log_queue.put(f"[{prefix}] ✅ 完成 ({duration:.1f}s)")
        result_queue.put(("success", cluster_id, gpu_id, duration))
    else:
        log_queue.put(f"[{prefix}] ❌ 失败 (code={return_code}, {duration:.1f}s)")
        result_queue.put(("failed", cluster_id, gpu_id, duration))


def log_printer(log_queue, stop_event):
    """持续打印日志"""
    while not stop_event.is_set() or not log_queue.empty():
        try:
            msg = log_queue.get(timeout=0.1)
            print(msg, flush=True)
        except Empty:
            continue


def main():
    import argparse
    from threading import Event

    parser = argparse.ArgumentParser(description='并行训练所有Cluster的CARD - LaMP-7')
    parser.add_argument('--preference-dir', type=str, 
                       default='./preference_datasets_lamp7',
                       help='Preference 数据目录（包含 preference_cluster_X.json）')
    parser.add_argument('--base-lora-dir', type=str,
                       default='./cluster_loras_lamp7',
                       help='Cluster LoRA 目录')
    parser.add_argument('--output-dir', type=str,
                       default='./card_models_lamp7',
                       help='输出目录')
    parser.add_argument('--base-model', type=str,
                       default='Qwen/Qwen3-8B',
                       help='基础模型（必须与训练 cluster LoRA 时使用的 base model 一致）')
    parser.add_argument('--num-clusters', type=int, required=True,
                       help='总的 cluster 数量，比如 60')
    parser.add_argument('--num-gpus', type=int, default=8,
                       help='可用 GPU 数（默认 8）')
    
    args = parser.parse_args()
    
    print("\n" + "=" * 80)
    print("🚀 并行训练CARD - LaMP-7")
    print("=" * 80)
    print(f"⏰ 开始: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"📁 Preference 目录: {args.preference_dir}")
    print(f"📁 LoRA 目录: {args.base_lora_dir}")
    print(f"📁 输出目录: {args.output_dir}")
    print(f"📦 Base Model: {args.base_model}")
    print(f"📊 Cluster 数量: {args.num_clusters}")
    print(f"📊 GPU 数量: {args.num_gpus}")
    print("=" * 80 + "\n")
    
    overall_start = time.time()
    
    result_queue = Queue()
    log_queue = Queue()
    stop_event = Event()
    
    log_thread = threading.Thread(target=log_printer, args=(log_queue, stop_event))
    log_thread.start()
    
    threads = []
    next_cluster = 0
    num_clusters = args.num_clusters
    num_gpus = args.num_gpus

    # 按波次调度：每次最多 num_gpus 个 cluster 并行
    while next_cluster < num_clusters:
        active_threads = []
        print(f"📦 新一波: clusters {next_cluster} ~ {min(next_cluster + num_gpus, num_clusters) - 1}\n", flush=True)

        for local_gpu_id in range(num_gpus):
            cid = next_cluster + local_gpu_id
            if cid >= num_clusters:
                break

            t = threading.Thread(
                target=train_cluster_on_gpu,
                args=(
                    cid,                     # cluster_id
                    local_gpu_id,            # GPU id: 0..num_gpus-1
                    result_queue,
                    log_queue,
                    args.preference_dir,
                    args.base_lora_dir,
                    args.output_dir,
                    args.base_model,
                ),
            )
            t.start()
            active_threads.append(t)
            time.sleep(2)  # 稍微错开一下启动时间，避免同时抢资源

        # 等这一波所有线程结束
        for t in active_threads:
            t.join()

        next_cluster += num_gpus
        print(f"\n✅ 当前这波完成，已处理到 cluster {next_cluster - 1}\n", flush=True)

    # 所有 cluster 跑完
    stop_event.set()
    log_thread.join()
    
    # 汇总结果
    overall_duration = time.time() - overall_start
    results = {"success": [], "failed": []}
    
    while not result_queue.empty():
        status, cid, gpu, dur = result_queue.get()
        results[status].append((cid, gpu, dur))
    
    print("\n" + "=" * 80)
    print("📊 最终统计")
    print("=" * 80)
    print(f"⏰ 总耗时: {overall_duration/60:.1f} 分钟")
    print(f"✅ 成功: {len(results['success'])} 个 / 共 {num_clusters} 个")
    
    if results["success"]:
        for cid, gpu, dur in sorted(results["success"]):
            print(f"  ✅ Cluster {cid} (GPU {gpu}): {dur/60:.1f} 分钟")
    
    if results["failed"]:
        print(f"\n❌ 失败: {len(results['failed'])} 个")
        for cid, gpu, dur in results["failed"]:
            print(f"  ❌ Cluster {cid} (GPU {gpu})，耗时 {dur/60:.1f} 分钟")
    
    print("=" * 80)
    return 0


if __name__ == "__main__":
    exit(main())

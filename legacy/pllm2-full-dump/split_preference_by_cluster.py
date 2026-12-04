#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
split_preference_by_cluster.py
把合并的 preference 文件按 cluster 拆分
python split_preference_by_cluster.py --input-files /opt/tiger/PLLM2.0/prefer
ence_lamp4_k60/preference_lamp4_0_30.json --output-dir /opt/tiger/PLLM2.0/preference_lamp4_k60

python split_preference_by_cluster.py --input-files /opt/tiger/PLLM2.0/preference_lamp7_qwen3_8b/preference_lamp7_0_5.json --output-dir /opt/tiger/PLLM2.0/preference_lamp7_k5
"""
import json
import os
from collections import defaultdict

def split_preferences(input_files, output_dir):
    """
    读取多个 preference 文件，按 cluster 拆分
    """
    print("🚀 拆分 Preference 文件")
    print("="*80)
    
    # 按 cluster 收集数据
    cluster_data = defaultdict(list)
    
    total_items = 0
    for input_file in input_files:
        print(f"📥 读取: {input_file}")
        
        if not os.path.exists(input_file):
            print(f"⚠️ 文件不存在，跳过")
            continue
        
        with open(input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        print(f"  条目数: {len(data)}")
        total_items += len(data)
        
        # 按 cluster 分组
        for item in data:
            cluster_id = item['cluster']
            cluster_data[cluster_id].append(item)
    
    print(f"\n✅ 总共读取: {total_items} 条")
    print(f"✅ 涉及 {len(cluster_data)} 个 cluster")
    
    # 保存每个 cluster 的数据
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\n💾 保存到: {output_dir}")
    
    for cluster_id in sorted(cluster_data.keys()):
        items = cluster_data[cluster_id]
        output_file = os.path.join(output_dir, f"preference_cluster_{cluster_id}.json")
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(items, f, ensure_ascii=False, indent=2)
        
        print(f"  ✅ Cluster {cluster_id}: {len(items)} 条 → {output_file}")
    
    print("\n" + "="*80)
    print("🎉 拆分完成！")
    print("="*80)
    
    # 统计
    from collections import Counter
    user_counts_per_cluster = {}
    for cluster_id, items in cluster_data.items():
        users = [item['in'] for item in items]
        user_counts_per_cluster[cluster_id] = len(set(users))
    
    print(f"\n📊 每个 cluster 的统计:")
    for cluster_id in sorted(cluster_data.keys()):
        items = cluster_data[cluster_id]
        num_users = user_counts_per_cluster[cluster_id]
        avg_per_user = len(items) / num_users if num_users > 0 else 0
        print(f"  Cluster {cluster_id}: {len(items)} 条, {num_users} 个用户, 平均 {avg_per_user:.1f} 条/用户")

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='按 cluster 拆分 preference 文件')
    parser.add_argument('--input-files', nargs='+', required=True,
                       help='输入文件列表')
    parser.add_argument('--output-dir', type=str, required=True,
                       help='输出目录')
    
    args = parser.parse_args()
    
    split_preferences(args.input_files, args.output_dir)

if __name__ == "__main__":
    main()
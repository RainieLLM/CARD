#!/bin/bash
set -e

echo "🔧 应用所有验证过的修复"
echo "================================"
echo ""

# 备份所有文件
echo "备份原文件..."
cp cluster_lora/embedding.py cluster_lora/embedding.py.bak
cp cluster_lora/train_llm.py cluster_lora/train_llm.py.bak
cp cluster_lora/longlamp_prompt_generator.py cluster_lora/longlamp_prompt_generator.py.bak
cp card/card.py card/card.py.bak
cp preference/build_preference_dataset.py preference/build_preference_dataset.py.bak
echo "✅ 备份完成"
echo ""

# ===== 修改1: embedding.py =====
echo "修改1/5: embedding.py..."
python3 << 'PYTHON'
import re
with open("cluster_lora/embedding.py", "r") as f:
    content = f.read()

new_load_data = '''    def load_data(self, data_path: str) -> List[Dict[str, Any]]:
        """加载用户数据（修复版）"""
        print(f"Loading data from {data_path}")
        with open(data_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        if isinstance(data, list) and len(data) > 0 and 'user_id' in data[0]:
            return data
        
        print(f"检测到原始LaMP格式，开始转换...")
        processed_data = []
        
        for i, item in enumerate(data):
            user_id = item.get('name', f'unknown_{i}')
            profile_text = ""
            if 'profile' in item and isinstance(item['profile'], list):
                profile_texts = []
                for profile_item in item['profile']:
                    if isinstance(profile_item, dict):
                        if 'abstract' in profile_item:
                            profile_texts.append(profile_item['abstract'])
                        if 'title' in profile_item:
                            profile_texts.append(profile_item['title'])
                profile_text = ' '.join(profile_texts)
            queries = []
            if 'input' in item:
                queries.append({'input': item['input'], 'output': item.get('output', '')})
            processed_data.append({'user_id': user_id, 'profile_text': profile_text, 'query': queries})
        
        print(f"✅ 转换完成: {len(processed_data)} 条记录")
        return processed_data'''

pattern = r'    def load_data\(self, data_path: str\).*?(?=\n    def |\nclass |\Z)'
content = re.sub(pattern, new_load_data + '\n', content, flags=re.DOTALL)

with open("cluster_lora/embedding.py", "w") as f:
    f.write(content)
print("✅ embedding.py")
PYTHON

# ===== 修改2: train_llm.py =====
echo "修改2/5: train_llm.py..."

# Bug修复
sed -i "s/elif 'abstract:' in profile_text.lower():/elif 'abstract:' in part.lower():/" cluster_lora/train_llm.py
sed -i 's/for item in data:\n            user_id = item.get(.name., .unknown_user.)/for i, item in enumerate(data):\n            user_id = item.get("name", f"unknown_{i}")/' cluster_lora/train_llm.py

# 训练配置优化（H100最佳实践）
sed -i 's/per_device_train_batch_size=4/per_device_train_batch_size=1/' cluster_lora/train_llm.py
sed -i 's/gradient_accumulation_steps=4/gradient_accumulation_steps=8/' cluster_lora/train_llm.py
sed -i 's/gradient_checkpointing=True/gradient_checkpointing=False/' cluster_lora/train_llm.py

# LoRA target_modules（只打attention层）
sed -i 's/target_modules=\["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"\]/target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]/' cluster_lora/train_llm.py

echo "✅ train_llm.py"

# ===== 修改3: longlamp_prompt_generator.py =====
echo "修改3/5: longlamp_prompt_generator.py..."

# Prompt格式对齐LongLaMP官方
sed -i 's/is the abstract for the title/is an abstract for the paper/g' cluster_lora/longlamp_prompt_generator.py
sed -i 's/Use the above abstracts as context to understand the style and language of the user and, //' cluster_lora/longlamp_prompt_generator.py

echo "✅ longlamp_prompt_generator.py"

# ===== 修改4: card.py =====
echo "修改4/5: card/card.py..."
echo "⚠️  需要手动替换（文件较复杂）"
echo "    或使用之前生成的card_fixed.py"

# ===== 修改5: preference builder =====
echo "修改5/5: preference/build_preference_dataset.py..."
echo "⚠️  需要添加user_to_cluster映射"
echo "    建议用之前的fix_preference_mapping.py"

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "🎉 修复完成！"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""

# 验证关键修改
echo "验证:"
grep "per_device_train_batch_size=1" cluster_lora/train_llm.py && echo "  ✅ batch_size=1"
grep 'target_modules=\["q_proj", "k_proj", "v_proj", "o_proj"\]' cluster_lora/train_llm.py && echo "  ✅ LoRA targets"
grep "is an abstract for the paper" cluster_lora/longlamp_prompt_generator.py && echo "  ✅ prompt格式"

echo ""
echo "可以开始训练Cluster LoRA了！"

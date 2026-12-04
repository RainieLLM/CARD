#!/bin/bash
echo "🔧 应用所有已验证的修复..."

# 备份
cp cluster_lora/embedding.py cluster_lora/embedding.py.bak
cp cluster_lora/train_llm.py cluster_lora/train_llm.py.bak
cp cluster_lora/longlamp_prompt_generator.py cluster_lora/longlamp_prompt_generator.py.bak

# 修改1-3: 用sed快速修复
sed -i 's/per_device_train_batch_size=4/per_device_train_batch_size=1/' cluster_lora/train_llm.py
sed -i 's/gradient_accumulation_steps=4/gradient_accumulation_steps=8/' cluster_lora/train_llm.py
sed -i 's/target_modules=\["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"\]/target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]/' cluster_lora/train_llm.py
sed -i "s/elif 'abstract:' in profile_text.lower():/elif 'abstract:' in part.lower():/" cluster_lora/train_llm.py

# 修改4: prompt格式
sed -i 's/is the abstract for the title/is an abstract for the paper/g' cluster_lora/longlamp_prompt_generator.py
sed -i 's/Use the above abstracts as context to understand the style and language of the user and, //' cluster_lora/longlamp_prompt_generator.py

echo "✅ 所有sed修复完成"

# 修复embedding.py需要Python脚本（格式复杂）
python3 << 'PYTHON'
# 修复embedding.py的load_data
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

print("✅ embedding.py修复完成")
PYTHON

echo ""
echo "🎉 所有修复完成！"
echo ""
echo "验证关键配置:"
grep "per_device_train_batch_size=1" cluster_lora/train_llm.py && echo "  ✅ batch_size=1"
grep 'target_modules=\["q_proj", "k_proj", "v_proj", "o_proj"\]' cluster_lora/train_llm.py && echo "  ✅ LoRA只打Q/K/V/O"
grep "is an abstract for the paper" cluster_lora/longlamp_prompt_generator.py && echo "  ✅ prompt格式正确"

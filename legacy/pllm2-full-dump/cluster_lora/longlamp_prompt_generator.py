#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LongLaMP风格的Prompt生成器
与train_llm.py保持一致的prompt构建逻辑
"""

import re
from typing import List, Dict, Any, Optional
from transformers import AutoTokenizer

class LongLaMPPromptGenerator:
    """LongLaMP风格的Prompt生成器，与train_llm.py保持一致"""
    
    def __init__(self, task_type: str = "general", max_length: int = 512, tokenizer=None):
        self.task_type = task_type
        self.max_length = max_length
        self.tokenizer = tokenizer
    
    def extract_first_n_words(self, text: str, n: int = 750) -> str:
        """提取前N个单词"""
        if not text:
            return ""
        words = text.split()
        first_n_words = words[:n]
        return ' '.join(first_n_words)
    
    def create_generation_topic_prompt(self, inp: str, profile_data: List[Dict[str, Any]], max_length: int = None, tokenizer=None) -> str:
        """创建主题写作的prompt，与train_llm.py保持一致"""
        if not profile_data:
            return inp
        
        prompts = []
        max_len = max_length or self.max_length
        tok = tokenizer or self.tokenizer
        
        for p in profile_data:
            if 'input' in p and 'output' in p:
                if tok:
                    # 使用tokenizer进行长度控制
                    tokens = tok(p["output"], max_length=max_len, truncation=True)
                    content = tok.batch_decode([tokens['input_ids']], skip_special_tokens=True)[0]
                else:
                    # 如果没有tokenizer，直接截断
                    content = self.extract_first_n_words(p["output"], max_len // 4)
                
                prompt = f'"{p["input"]}" is a summary for "{content}" '
                prompts.append(prompt)
        
        if prompts:
            profile_text = ", and ".join(prompts)
            return f'{profile_text}. Following the given patterns, {inp}'
        else:
            return inp
    
    def create_generation_product_review_prompt(self, inp: str, profile_data: List[Dict[str, Any]], max_length: int = None, tokenizer=None) -> str:
        """创建产品评论的prompt，与train_llm.py保持一致"""
        if not profile_data:
            return inp
        
        prompts = []
        max_len = max_length or self.max_length
        tok = tokenizer or self.tokenizer
        
        for p in profile_data:
            if 'overall' in p and 'description' in p and 'summary' in p and 'reviewText' in p:
                if tok:
                    # 使用tokenizer进行长度控制
                    tokens = tok(p["reviewText"], max_length=max_len, truncation=True)
                    review_text = tok.batch_decode([tokens['input_ids']], skip_special_tokens=True)[0]
                else:
                    # 如果没有tokenizer，直接截断
                    review_text = self.extract_first_n_words(p["reviewText"], max_len // 4)
                
                prompt = f'"{p["overall"]}" is a rating for the product with description "{p["description"]}". "{p["summary"]}" is summary for "{review_text}" '
                prompts.append(prompt)
        
        if prompts:
            profile_text = ", and ".join(prompts)
            return f'{profile_text}. Following the given patterns {inp}'
        else:
            return inp
    
    def create_abstract_paper_prompt(self, inp: str, profile_data: List[Dict[str, Any]], max_length: int = None, tokenizer=None) -> str:
        """创建学术摘要的prompt，与train_llm.py保持一致"""
        if not profile_data:
            return inp
        
        prompts = []
        max_len = max_length or self.max_length
        tok = tokenizer or self.tokenizer
        
        for p in profile_data:
            if 'abstract' in p and 'title' in p:
                # 提取前750个单词
                extracted_text = self.extract_first_n_words(p["abstract"], 750)
                
                if tok:
                    # 使用tokenizer进行长度控制
                    tokens = tok(extracted_text, max_length=max_len, truncation=True)
                    abstract_text = tok.batch_decode([tokens['input_ids']], skip_special_tokens=True)[0]
                else:
                    # 如果没有tokenizer，直接截断
                    abstract_text = self.extract_first_n_words(extracted_text, max_len // 2)
                
                prompt = f'"{abstract_text}" is an abstract for the paper "{p["title"]}"'
                prompts.append(prompt)
        
        if prompts:
            profile_text = ", and ".join(prompts)
            return f'{profile_text}. {inp}'
        else:
            return inp
    
    def create_email_generation_prompt(self, inp: str, profile_data: List[Dict[str, Any]], max_length: int = None, tokenizer=None) -> str:
        """创建邮件生成的prompt，与train_llm.py保持一致"""
        if not profile_data:
            return inp
        
        prompts = []
        max_len = max_length or self.max_length
        tok = tokenizer or self.tokenizer
        
        for p in profile_data:
            if 'title' in p and 'text' in p:
                if tok:
                    # 使用tokenizer进行长度控制
                    tokens = tok(p["text"], max_length=max_len, truncation=True)
                    text = tok.batch_decode([tokens['input_ids']], skip_special_tokens=True)[0]
                else:
                    # 如果没有tokenizer，直接截断
                    text = self.extract_first_n_words(p["text"], max_len // 2)
                
                prompt = f'"{p["title"]}" is the title for "{text}" '
                prompts.append(prompt)
        
        if prompts:
            profile_text = ", and ".join(prompts)
            return f'{profile_text}. {inp}'
        else:
            return inp
    
    def generate_prompt(self, input_text: str, profile_data: List[Dict[str, Any]], 
                       task_type: Optional[str] = None, max_length: int = None) -> str:
        """根据任务类型生成相应的prompt，与train_llm.py保持一致"""
        task = task_type or self.task_type
        max_len = max_length or self.max_length
        
        if task == "generation_abstract":
            return self.create_abstract_paper_prompt(input_text, profile_data, max_len, self.tokenizer)
        elif task == "topic_writing":
            return self.create_generation_topic_prompt(input_text, profile_data, max_len, self.tokenizer)
        elif task == "product_review_writing":
            return self.create_generation_product_review_prompt(input_text, profile_data, max_len, self.tokenizer)
        elif task == "email_generation":
            return self.create_email_generation_prompt(input_text, profile_data, max_len, self.tokenizer)
        else:
            # 默认使用摘要生成格式
            return self.create_abstract_paper_prompt(input_text, profile_data, max_len, self.tokenizer)

def create_longlamp_prompt_generator(task_type: str = "general", max_length: int = 512, tokenizer=None):
    """创建LongLaMP风格的prompt生成器"""
    return LongLaMPPromptGenerator(task_type, max_length, tokenizer)

# 使用示例
if __name__ == "__main__":
    # 创建生成器
    generator = create_longlamp_prompt_generator("generation_abstract")
    
    # 示例数据
    sample_profile = [
        {
            "title": "Machine Learning Applications",
            "abstract": "This paper explores various applications of machine learning in modern computing systems, focusing on neural networks and deep learning approaches. The research demonstrates significant improvements in performance across multiple domains including computer vision, natural language processing, and robotics."
        }
    ]
    
    sample_input = "Please generate an abstract for a paper about neural networks"
    
    # 生成prompt
    prompt = generator.generate_prompt(sample_input, sample_profile)
    print("生成的Prompt:")
    print(prompt)

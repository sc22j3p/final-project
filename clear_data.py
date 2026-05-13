# -*- coding: utf-8 -*-
"""
医疗数据精准清洗脚本
"""

import json
import re
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class MedicalCleanerPro:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1,3),
            stop_words=['孩子','治疗','症状','医生','家长','需要','可以']
        )

    def load_data(self, path):
        """加载JSONL数据"""
        with open(path, 'r', encoding='utf-8') as f:
            return pd.DataFrame([
                json.loads(line) 
                for line in f if line.strip()
            ])

    def structural_clean(self, text):
        """结构化清洗"""
        # 去除序号标记
        text = re.sub(r'①|②|③|④|⑤|⑥', '', text)
        # 标准化标点
        text = re.sub(r'，+', '，', text)
        return text.strip('，。')

    def content_filter(self, conv):
        """内容过滤"""
        q = conv[0]['content']
        a = conv[1]['content']
        
        # 基础过滤
        if len(q) < 15 or len(a) < 30:
            return False
        
        # 黑名单过滤
        black_patterns = [
            r'点击咨询', r'具体用药请到正规医院咨询',
            r'微信号：\w+', r'QQ群：\d+'
        ]
        if any(re.search(p, q+a) for p in black_patterns):
            return False
        
        # 回答有效性验证
        required_keywords = ['建议', '可以', '需要']
        if not any(kw in a for kw in required_keywords):
            return False
        
        return True
    
    def exact_deduplicate(self, df):
        """精确去重"""
        print("\n=== 精确去重 ===")
        # 创建进度条
        pbar = tqdm(total=len(df), desc="检测重复项")
    
        # 使用哈希值加速检测
        seen = set()
        duplicates = []

        # 生成唯一键（优化内存）
        df['hash_key'] = df['conversation'].apply(
        lambda x: hash(f"{x[0]['content']}_{x[1]['content']}")
        )
        # 检测重复项
        for idx, row in df.iterrows():
            if row['hash_key'] in seen:
                duplicates.append(idx)
            else:
                seen.add(row['hash_key'])
            pbar.update(1)
    
        pbar.close()
        print(f"发现精确重复项：{len(duplicates)}条")
        
        # 删除辅助列
        df = df.drop(columns=['hash_key'])
        return df.drop(index=duplicates).reset_index(drop=True)


    def semantic_deduplicate(self, df):
        """语义去重"""
        print("\n=== 语义去重 ===")
        
        # 确保索引连续
        df = df.reset_index(drop=True)
        total = len(df)
        
        # 生成文本特征
        texts = df['conversation'].apply(
            lambda x: f"{x[0]['content'][:200]}||{x[1]['content'][:200]}"  # 截断提升效率
        )
        tfidf = self.vectorizer.fit_transform(texts)
        
        # 分块计算相似度（内存优化）
        duplicates = set()
        CHUNK_SIZE = 5000  # 根据内存调整
        
        for i in tqdm(range(0, total, CHUNK_SIZE), desc="处理分块"):
            end = min(i+CHUNK_SIZE, total)
            chunk = tfidf[i:end]
            sim_chunk = cosine_similarity(chunk, tfidf)
            
            for idx in range(chunk.shape[0]):
                global_idx = i + idx
                if global_idx not in duplicates:
                    # 仅检测后续行
                    matches = [j for j in range(global_idx+1, total) 
                              if sim_chunk[idx][j] > 0.85]
                    duplicates.update(matches)
        
        print(f"发现相似重复项：{len(duplicates)}条")
        return df.drop(index=duplicates, errors='ignore').reset_index(drop=True)
    
    

    def pipeline(self, input_path, output_path):
        # 数据加载
        df = self.load_data(input_path)
        print(f"原始数据量：{len(df)}")
        
        # 结构化清洗
        df['conversation'] = df['conversation'].apply(
            lambda conv: [
                {"role": "user", "content": self.structural_clean(conv[0]['content'])},
                {"role": "assistant", "content": self.structural_clean(conv[1]['content'])}
            ]
        )
        
        # 内容过滤
        df = df[df['conversation'].apply(self.content_filter)]
        print(f"内容过滤后：{len(df)}")
        
        # 精确去重
        df = self.exact_deduplicate(df)
        print(f"精确去重后：{len(df)}")
        
        # 语义去重
        df = self.semantic_deduplicate(df)
        print(f"最终数据量：{len(df)}")
        
        # 保存结果
        df.to_json(output_path, orient='records', lines=True, force_ascii=False)

if __name__ == "__main__":
    cleaner = MedicalCleanerPro()
    
    INPUT_PATH = Path(r"C:/Users/彭嘉蕊/Desktop/ChatGLM3/ChatGLM3-main/my data/test_data.jsonl")
    OUTPUT_PATH = Path(r"C:/Users/彭嘉蕊/Desktop/ChatGLM3/ChatGLM3-main/my data/test_cleaned_data.jsonl")
    
    cleaner.pipeline(INPUT_PATH, OUTPUT_PATH)
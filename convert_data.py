# -*- coding: utf-8 -*-
"""
医疗数据预处理脚本

"""

import json
import pandas as pd
from pathlib import Path
from tqdm import tqdm

# ===================== 配置区 =====================
INPUT_PATH = Path(r"C:/Users/彭嘉蕊/Desktop/症状数据集/cMedQA2-master/cMedQA2-master/formatted_qa.csv")
OUTPUT_PATH = Path(r"C:/Users/彭嘉蕊/Desktop/ChatGLM3/ChatGLM3-main/my data/test_data.jsonl")
MANUAL_ENCODING = 'utf-8-sig'  # 明确指定BOM编码

# 手动指定列名（根据实际CSV修改）
ASK_COLUMN = "question"    # 修改为实际的提问列名
ANSWER_COLUMN = "answer"  # 修改为实际的回答列名
# =================================================

def simple_clean(text):
    """基础清洗函数"""
    if not isinstance(text, str):
        return ""
    
    # 替换特殊空白字符
    text = text.replace('\r\n', '\n').replace('\u3000', ' ')
    
    # 移除不可见控制字符（保留换行符）
    return ''.join([c for c in text if ord(c) >= 32 or c == '\n']).strip()

def main():
    # 1. 读取数据
    try:
        # 强制指定列名（忽略CSV原有列名）
        df = pd.read_csv(
            INPUT_PATH,
            usecols=[ASK_COLUMN, ANSWER_COLUMN],  # 只读取指定两列
            dtype=str,
            header=0  # 使用第一行作为列名
        )
    except Exception as e:
        print(f"文件读取失败：{str(e)}")
        return

    # 2. 数据校验
    print("\n=== 数据校验 ===")
    print(f"总数据量：{len(df)}")
    print("前3条样例：")
    for i in range(min(3, len(df))):
        print(f"[提问] {df.iloc[i][ASK_COLUMN][:50]}...")
        print(f"[回答] {df.iloc[i][ANSWER_COLUMN][:50]}...\n")

    # 3. 处理数据
    valid_count = 0
    with open(OUTPUT_PATH, 'w', encoding='utf-8') as f:
        for index, row in tqdm(df.iterrows(), total=len(df)):
            # 基础清洗
            question = simple_clean(row[ASK_COLUMN])
            answer = simple_clean(row[ANSWER_COLUMN])
            
            # 基础验证
            if 5 <= len(question) <= 1000 and 5 <= len(answer) <= 2000:
                f.write(json.dumps({
                    "conversation":[
                        {"role": "user", "content": question},
                        {"role": "assistant", "content": answer}
                    ]
                }, ensure_ascii=False) + "\n")
                valid_count += 1

    # 4. 输出统计
    print(f"\n处理完成！有效数据：{valid_count}/{len(df)}")
    print(f"输出路径：{OUTPUT_PATH}")

if __name__ == "__main__":
    # 创建输出目录
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    main()
import os
import json
import pandas as pd
import numpy as np
from tqdm import tqdm
from metrics import (
    compute_rougeL, compute_bleu, compute_bertscore, specificity_score
)
from sklearn.preprocessing import MinMaxScaler

output_dir = "./outputs 1-1"
results_dir = "./results"
os.makedirs(results_dir, exist_ok=True)

# 收集所有生成文件
all_files = [f for f in os.listdir(output_dir) if f.endswith('.jsonl')]
records = []
for file in tqdm(all_files, desc="读取生成文件"):
    file_path = os.path.join(output_dir, file)
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            records.append(json.loads(line))

print(f"共加载 {len(records)} 条样本")

# 计算每个样本的各指标
for item in tqdm(records, desc="计算指标"):
    ref = item['ref_answer']
    hyp = item['model_answer']
    item['rougeL'] = compute_rougeL(ref, hyp)
    item['bleu'] = compute_bleu(ref, hyp)
    item['bertscore'] = compute_bertscore(ref, hyp)
    item['specificity'] = specificity_score(hyp)

df = pd.DataFrame(records)

# 按专业分组计算平均分（这里模型只有一个，但留model字段备用）
grouped = df.groupby(['specialty']).agg({
    'rougeL': 'mean',
    'bleu': 'mean',
    'bertscore': 'mean',
    'specificity': 'mean'
}).reset_index()

# 保存原始平均分
grouped.to_csv(os.path.join(results_dir, 'raw_scores_by_specialty.csv'), index=False)

# 可选：计算综合得分（归一化后加权）
metric_cols = ['rougeL', 'bleu', 'bertscore', 'specificity']
scaler = MinMaxScaler()
grouped_scaled = grouped.copy()
grouped_scaled[metric_cols] = scaler.fit_transform(grouped[metric_cols])

# 权重（可根据需要调整）
weights = {'rougeL':0.15, 'bleu':0.1, 'bertscore':0.35, 'specificity':0.4}
grouped_scaled['composite'] = sum(grouped_scaled[col] * weights[col] for col in weights)

# 保存综合得分
grouped_scaled[['specialty', 'composite']].to_csv(os.path.join(results_dir, 'composite_scores.csv'), index=False)

print("\n各专业原始平均分：")
print(grouped.to_string(index=False))

print("\n综合得分（归一化后加权）：")
print(grouped_scaled[['specialty', 'composite']].to_string(index=False))

print(f"\n结果已保存至 {results_dir}")
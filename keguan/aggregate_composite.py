import os
import pandas as pd
import glob

# ========= 配置 =========
RESULTS_ROOT = "./results"          # 存放所有模型结果的主目录
OUTPUT_DIR = "./aggregated"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 收集所有模型子目录
model_dirs = [d for d in os.listdir(RESULTS_ROOT) if os.path.isdir(os.path.join(RESULTS_ROOT, d))]
model_dirs.sort()  # 确保顺序一致

# 初始化一个字典，用于存储每个模型的数据
composite_dict = {}

for model_dir in model_dirs:
    model_path = os.path.join(RESULTS_ROOT, model_dir)
    composite_file = os.path.join(model_path, "composite_scores.csv")
    if not os.path.exists(composite_file):
        print(f"警告：{model_dir} 中缺少 composite_scores.csv，跳过")
        continue

    # 读取 composite_scores.csv
    df = pd.read_csv(composite_file)
    # 确保有 specialty 和 composite 列
    if 'specialty' not in df.columns or 'composite' not in df.columns:
        print(f"警告：{composite_file} 列名不正确，跳过")
        continue

    # 以 specialty 为索引，提取 composite 列
    df = df.set_index('specialty')
    composite_dict[model_dir] = df['composite']

# 合并所有模型的数据为一个 DataFrame
composite_matrix = pd.DataFrame(composite_dict)

# 保存矩阵
composite_matrix.to_csv(os.path.join(OUTPUT_DIR, "composite_matrix.csv"))
print("综合得分矩阵已保存至 aggregated/composite_matrix.csv")
print(composite_matrix)
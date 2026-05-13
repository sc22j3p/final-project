import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from math import pi

OUTPUT_DIR = "./aggregated"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 读取矩阵（行是专业，列是模型）
matrix = pd.read_csv(os.path.join(OUTPUT_DIR, "composite_matrix.csv"), index_col=0)

# ========= 1. 热力图 =========
plt.figure(figsize=(12, 10))
sns.heatmap(matrix, annot=True, fmt=".3f", cmap="YlGnBu",
            cbar_kws={'label': 'Composite Score'})
plt.title("Model Performance Across Specialties (Composite Score)")
plt.xlabel("Model")
plt.ylabel("Specialty")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "heatmap.png"), dpi=300)
plt.show()

# ========= 2. 领域内 vs 领域外对比 =========
# 假设模型与专业按顺序一一对应：第i个模型对应第i个专业
# 如果实际对应关系不同，请根据训练设置调整下面的映射
specialties = matrix.index.tolist()      # 专业名称列表（按当前顺序）
models = matrix.columns.tolist()          # 模型名称列表

# 检查长度一致
if len(specialties) != len(models):
    print("警告：专业数与模型数不一致，无法进行领域内外对比。")
else:
    # 对角线得分（领域内）
    in_domain = [matrix.loc[specialties[i], models[i]] for i in range(len(specialties))]
    # 领域外平均得分（每个模型去掉自身专业）
    out_domain_means = []
    for i, model in enumerate(models):
        scores = matrix.loc[:, model].values
        out_scores = np.delete(scores, i)   # 去掉对应位置的专业得分
        out_domain_means.append(np.mean(out_scores))

    # 绘制柱状图
    x = np.arange(len(models))
    width = 0.35

    fig, ax = plt.subplots(figsize=(14, 6))
    bars1 = ax.bar(x - width/2, in_domain, width, label='In-domain', color='steelblue')
    bars2 = ax.bar(x + width/2, out_domain_means, width, label='Out-domain (avg)', color='lightcoral')

    ax.set_xlabel('Model')
    ax.set_ylabel('Composite Score')
    ax.set_title('In-domain vs Out-domain Performance')
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=45, ha='right')
    ax.legend()

    # 添加数值标签
    for bar in bars1:
        height = bar.get_height()
        ax.annotate(f'{height:.3f}', xy=(bar.get_x() + bar.get_width()/2, height),
                    xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=9)
    for bar in bars2:
        height = bar.get_height()
        ax.annotate(f'{height:.3f}', xy=(bar.get_x() + bar.get_width()/2, height),
                    xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "in_vs_out.png"), dpi=300)
    plt.show()

# ========= 3. 雷达图（每个模型一张） =========
def plot_radar(model_name, scores, categories):
    N = len(categories)
    angles = [n / float(N) * 2 * pi for n in range(N)]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    scores_plot = list(scores) + [scores[0]]
    ax.plot(angles, scores_plot, 'o-', linewidth=2, label=model_name)
    ax.fill(angles, scores_plot, alpha=0.25)
    ax.set_thetagrids([a * 180/pi for a in angles[:-1]], categories)
    ax.set_ylim(0, 1)
    ax.set_title(f"Performance Profile of {model_name}")
    ax.legend(loc='upper right')
    plt.tight_layout()
    return fig

for model in models:
    scores = matrix.loc[:, model].values
    fig = plot_radar(model, scores, specialties)
    fig.savefig(os.path.join(OUTPUT_DIR, f"radar_{model}.png"), dpi=300)
    plt.close(fig)

print("所有图表已保存至 aggregated/ 目录")
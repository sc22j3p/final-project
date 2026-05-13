import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from math import pi

OUTPUT_DIR = "./aggregated"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 读取并转换数据
df = pd.read_csv(os.path.join(OUTPUT_DIR, "composite_matrix.csv"), index_col=0)
for col in df.columns:
    df[col] = df[col].astype(str).str.strip()
    df[col] = df[col].apply(lambda x: float(x.rstrip('%'))/100.0 if x.endswith('%') else float(x))
df = df.astype(float)
matrix = df

# ========= 1. 热力图 =========
plt.figure(figsize=(12, 10))
sns.heatmap(matrix, annot=True, fmt=".2%", cmap="YlGnBu",
            cbar_kws={'label': 'Composite Score'})
plt.title("Model Performance Across Specialties (Composite Score)")
plt.xlabel("Model")
plt.ylabel("Specialty")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "heatmap.png"), dpi=300)
plt.show()

# ========= 2. 领域内 vs 领域外对比 =========
specialties = matrix.index.tolist()
models = matrix.columns.tolist()

if len(specialties) != len(models):
    print("警告：专业数与模型数不一致，无法进行领域内外对比。")
else:
    in_domain = [matrix.loc[specialties[i], models[i]] for i in range(len(specialties))]
    out_domain_means = []
    for i, model in enumerate(models):
        scores = matrix.loc[:, model].values
        out_scores = np.delete(scores, i)
        out_domain_means.append(np.mean(out_scores))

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

    for bar in bars1:
        height = bar.get_height()
        ax.annotate(f'{height*100:.2f}%', xy=(bar.get_x() + bar.get_width()/2, height),
                    xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=9)
    for bar in bars2:
        height = bar.get_height()
        ax.annotate(f'{height*100:.2f}%', xy=(bar.get_x() + bar.get_width()/2, height),
                    xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "in_vs_out.png"), dpi=300)
    plt.show()

# ========= 3. 雷达图 =========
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
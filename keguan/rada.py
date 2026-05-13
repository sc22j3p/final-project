import os
import pandas as pd
import matplotlib.pyplot as plt
from math import pi

# ==================== 可手动修改的字体大小配置 ====================
TITLE_SIZE = 18        # 图表标题字体大小
LABEL_SIZE = 16        # 角度坐标标签（专业名称）字体大小
LEGEND_SIZE = 14        # 图例字体大小
TICK_SIZE = 12          # 径向刻度标签字体大小
# =================================================================

OUTPUT_DIR = "./aggregated"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 读取矩阵（行：专业，列：模型）
matrix = pd.read_csv(os.path.join(OUTPUT_DIR, "composite_matrix.csv"), index_col=0)
specialties = matrix.index.tolist()
models = matrix.columns.tolist()


def plot_radar(model_name, scores, categories,
               title_size=TITLE_SIZE,
               label_size=LABEL_SIZE,
               legend_size=LEGEND_SIZE,
               tick_size=TICK_SIZE):
    """
    绘制单个模型的雷达图
    """
    N = len(categories)
    angles = [n / float(N) * 2 * pi for n in range(N)]
    angles += angles[:1]  # 闭合

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    scores_plot = list(scores) + [scores[0]]

    # 绘制数据
    ax.plot(angles, scores_plot, 'o-', linewidth=2, label=model_name)
    ax.fill(angles, scores_plot, alpha=0.25)

    # 设置角度网格标签（专业名称）
    ax.set_thetagrids([a * 180 / pi for a in angles[:-1]],
                      categories, fontsize=label_size)

    # 设置径向刻度标签大小
    ax.tick_params(axis='y', labelsize=tick_size)

    # 标题
    ax.set_title(f"Performance Profile of {model_name}", fontsize=title_size)

    # 图例
    ax.legend(loc='upper right', prop={'size': legend_size})

    ax.set_ylim(0, 1)  # 根据你的得分范围调整此处
    plt.tight_layout()
    return fig


# 为每个模型生成雷达图
for model in models:
    scores = matrix.loc[:, model].values
    fig = plot_radar(model, scores, specialties)
    fig.savefig(os.path.join(OUTPUT_DIR, f"radar_{model}.png"), dpi=300)
    plt.close(fig)

print("所有雷达图已保存至 aggregated/ 目录")
"""
检测对话数据集的 token 长度分布（无绘图），为设置 MAX_LENGTH 提供依据。
数据格式：每条包含 "conversation" 字段，值为 [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]
"""

import os
import numpy as np
from tqdm import tqdm
from transformers import AutoTokenizer
from datasets import load_dataset

# ================= 用户修改区 =================
TRAIN_FILE = "my data/rouge/1_1000.jsonl"   # 你的数据文件路径
BASE_MODEL_ID = "THUDM/chatglm3-6b"          # 模型名称
CACHE_DIR = r"C:/chatglm_models"             # 与 train.py 一致的缓存目录
# ==============================================

def compute_token_lengths(data_file, model_id, cache_dir):
    """返回每个样本的 token 长度列表（包含特殊 token）"""
    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        trust_remote_code=True,
        cache_dir=cache_dir
    )
    dataset = load_dataset("json", data_files=data_file, split="train")
    lengths = []
    for ex in tqdm(dataset, desc="处理样本"):
        conv = ex.get("conversation")
        if not conv or len(conv) != 2:
            continue
        user_text = conv[0].get("content", "").strip()
        assistant_text = conv[1].get("content", "").strip()
        full_text = f"问：{user_text}\n答：{assistant_text}"
        tokens = tokenizer.encode(full_text, add_special_tokens=True)
        lengths.append(len(tokens))
    return lengths

def print_statistics(lengths):
    """打印长度统计信息"""
    arr = np.array(lengths)
    stats = {
        "最小值": np.min(arr),
        "最大值": np.max(arr),
        "平均值": np.mean(arr),
        "中位数": np.median(arr),
        "95% 分位数": np.percentile(arr, 95),
        "99% 分位数": np.percentile(arr, 99),
    }
    print("\n========== Token 长度统计 ==========")
    for k, v in stats.items():
        print(f"{k:12}: {v:.1f}")
    return stats

def suggest_max_length(stats):
    """根据统计给出 MAX_LENGTH 建议"""
    print("\n========== MAX_LENGTH 建议 ==========")
    print(f"• 覆盖 95% 样本：MAX_LENGTH = {int(stats['95% 分位数'])}")
    print(f"• 覆盖 99% 样本：MAX_LENGTH = {int(stats['99% 分位数'])}")
    print(f"• 当前训练脚本中的 MAX_LENGTH = 512")
    if stats['99% 分位数'] > 256:
        print("⚠️ 当前 MAX_LENGTH 可能无法覆盖 1% 的长样本，若显存允许可适当增大。")
    else:
        print("✅ 当前 MAX_LENGTH 足够覆盖 99% 的样本，若显存紧张可尝试降低。")

if __name__ == "__main__":
    if not os.path.exists(TRAIN_FILE):
        print(f"错误：文件 {TRAIN_FILE} 不存在，请检查路径。")
        exit(1)

    os.makedirs(CACHE_DIR, exist_ok=True)

    lengths = compute_token_lengths(TRAIN_FILE, BASE_MODEL_ID, CACHE_DIR)
    if not lengths:
        print("未找到有效样本，请检查数据格式。")
        exit(1)

    stats = print_statistics(lengths)
    suggest_max_length(stats)
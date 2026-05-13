# -*- coding: utf-8 -*-
import os
import json
import re
import random
from collections import Counter, defaultdict
from tqdm import tqdm
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

# ========= 环境 =========
os.environ.setdefault("HF_HOME", r"C:/chatglm_models")
os.environ.setdefault("TEMP",    r"C:/temp")

# ========= 可配置路径 =========
BASE_MODEL_ID = "THUDM/chatglm3-6b"
LORA_DIR      = "./chatglm3-lora-final-3-1"   # 与训练输出保持一致
# 修改为多个测试数据集路径
TEST_PATHS     = [
    r"my data/test/2_1000.jsonl",
    r"my data/test/4_1000.jsonl",
    r"my data/test/5_1000.jsonl",
    r"my data/test/6_1000.jsonl",
    r"my data/test/7_500.jsonl",
    r"my data/test/8_1000.jsonl",
]

# ========= 量化（如环境不支持可改为 None） =========
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16
)

# ========= gold 规范化 & 兜底 =========
def normalize_gold(ans):
    """把各种形式的答案统一成 A/B/C/D；支持 0~3、1~4、以及文本中包含的字母/数字。"""
    if ans is None:
        return ""
    s = str(ans).strip().upper()
    if s in ["A","B","C","D"]:
        return s
    if s.isdigit():
        n = int(s)
        if 0 <= n <= 3:
            return "ABCD"[n]
        if 1 <= n <= 4:
            return "ABCD"[n-1]
    m = re.search(r'([ABCD])', s)
    if m:
        return m.group(1)
    m = re.search(r'\b([0-3])\b', s)
    if m:
        return "ABCD"[int(m.group(1))]
    m = re.search(r'\b([1-4])\b', s)
    if m:
        return "ABCD"[int(m.group(1))-1]
    return ""

def robust_gold_fields(item):
    """依次尝试多个字段提取 gold（与训练口径一致的兜底）。"""
    for k in ["answer", "gold", "label", "answer_idx", "correct", "correct_answer"]:
        if k in item and item[k] not in (None, ""):
            return normalize_gold(item[k])
    return ""

# ========= 从原始文件构建"题干+选项"复合键 → gold =========
def _robust_letter_from_any(ans, options=None):
    """尽量把各种格式解析成 'A'/'B'/'C'/'D'；必要时用选项文本反查。"""
    if ans is None:
        return ""
    s_raw = str(ans)
    s = s_raw.strip().upper()

    if s in ["A","B","C","D"]:
        return s
    if s.isdigit():
        n = int(s)
        if 0 <= n <= 3: return "ABCD"[n]
        if 1 <= n <= 4: return "ABCD"[n-1]

    m = re.search(r'([ABCD])', s)
    if m: return m.group(1)
    m = re.search(r'([0-3])', s)
    if m: return "ABCD"[int(m.group(1))]
    m = re.search(r'([1-4])', s)
    if m: return "ABCD"[int(m.group(1))-1]

    mapping = {"①":"A","②":"B","③":"C","④":"D"}
    for k,v in mapping.items():
        if k in s_raw:
            return v

    if options:
        tgt = s_raw.replace(" ", "")
        for k in ["A","B","C","D"]:
            opt = str(options.get(k,"")).replace(" ", "")
            if opt and (tgt == opt or tgt in opt or opt in tgt):
                return k
    return ""

def _normalize_options_to_abcd(options):
    """把任意 options 规格化成大写 A/B/C/D 键，缺失补空串。"""
    opts = {}
    if isinstance(options, dict):
        opts = {str(k).upper(): str(v) for k, v in options.items()}
    elif isinstance(options, list) and len(options) >= 4:
        opts = { "ABCD"[i]: str(options[i]) for i in range(4) }
    for k in ["A","B","C","D"]:
        opts.setdefault(k, "")
    return opts

def _composite_key(question, options):
    """题干 + 规范化后的四个选项，组成复合键，避免题干重复导致的错位。"""
    q = (question or "").strip()
    opts = _normalize_options_to_abcd(options)
    return "||".join([q, f"A:{opts['A']}", f"B:{opts['B']}", f"C:{opts['C']}", f"D:{opts['D']}"])

def build_gold_map_from_jsonl(path):
    """
    返回 dict: key=题干+选项的复合键, val={"options": {...}, "gold": 'A'/'B'/'C'/'D' 或 ""}
    仅用 jsonl 读取，不依赖 datasets。
    """
    mp = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                ex = json.loads(line)
            except Exception:
                continue
            q = str(ex.get("question","")).strip()
            opts = _normalize_options_to_abcd(ex.get("options", {}))
            ans_val = ex.get("answer", ex.get("gold", ex.get("label", ex.get("answer_idx"))))
            gold = _robust_letter_from_any(ans_val, options=opts)
            key = _composite_key(q, opts)
            if key:
                mp[key] = {"options": opts, "gold": gold}
    return mp

# ========= 模型加载 =========
def load_finetuned_model():
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        trust_remote_code=True,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.float16,
        offload_folder="./offload"
    )
    model = PeftModel.from_pretrained(
        base_model,
        LORA_DIR,
        offload_folder="./offload"
    )
    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL_ID,
        trust_remote_code=True,
        cache_dir=os.environ.get("HF_HOME")
    )
    model.eval()
    return model, tokenizer

# ========= prompt 构造 =========
def format_prompt(question, options):
    opts = _normalize_options_to_abcd(options)
    prompt = f"问：{question.strip()}\n"
    for key in ["A", "B", "C", "D"]:
        prompt += f"{key}. {opts[key]}\n"
    prompt += "请直接回答正确选项的字母。\n答："
    return prompt

# ========= 为每个字母收集可能的"单 token 变体" =========
def _letter_token_variants(tokenizer, ch):
    """
    为每个字母收集若干可能的一次性 token 变体（如 'A'、' A'、'\nA' 等），
    仅保留"单 token"的编码 id，避免把多 token 的形式算进去。
    """
    variants = [ch, " " + ch, ch + " ", "\n" + ch, ch + "\n", "\t" + ch]
    ids = []
    for s in variants:
        t = tokenizer.encode(s, add_special_tokens=False)
        if len(t) == 1:
            ids.append(t[0])
    return sorted(set(ids))

# ========= 直读 logits 进行判别（不生成文本） =========
def infer_choice_logits(model, tokenizer, prompt, abcd_ids):
    """
    abcd_ids: dict like {"A":[ids...], "B":[...], "C":[...], "D":[...]}
    逻辑：前向一次，取最后位置 logits，分别在每个字母的候选 id 集合上做 logsumexp 打分，最高者为预测。
    """
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.no_grad():
        out = model(**inputs)
        logits = out.logits[:, -1, :]  # 取答案位置的 logits（最后一个位置）

    scores = {}
    for ch, ids in abcd_ids.items():
        if len(ids) == 0:
            scores[ch] = float("-inf")
        else:
            subset = logits[:, ids]                 # [1, k]
            scores[ch] = torch.logsumexp(subset, dim=-1).item()
    pred = max(scores, key=scores.get) if any(v > float("-inf") for v in scores.values()) else ""
    return pred, prompt + pred  # 返回 full_response 以便输出文件

# ========= 评估单个数据集 =========
def evaluate_dataset(model, tokenizer, test_path, abcd_ids):
    """评估单个数据集并返回准确率和其他统计信息"""
    print(f"\n=== 开始评估数据集: {test_path} ===")
    
    # 1) 构建（题干+选项）→ gold 映射
    gold_map = build_gold_map_from_jsonl(test_path)

    # 2) 读取测试数据
    with open(test_path, "r", encoding="utf-8") as f:
        test_data = [json.loads(line) for line in f]

    correct = 0
    total = 0
    full_results = []
    not_found_in_map = 0

    for idx, item in enumerate(tqdm(test_data, desc=f"处理 {os.path.basename(test_path)}")):
        question = str(item.get("question","")).strip()
        options  = item.get("options", {})
        opts_norm = _normalize_options_to_abcd(options)

        # 优先用"题干+选项"的复合键查表
        key  = _composite_key(question, opts_norm)
        gold = ""
        if key in gold_map:
            gold = gold_map[key].get("gold", "")
        else:
            not_found_in_map += 1
            gold = robust_gold_fields(item)

        # 保险：做一次选项一致性检查（极端情况下防错表）
        if gold and key in gold_map:
            src_opts = gold_map[key]["options"]
            same = sum(1 for k in ["A","B","C","D"] if str(src_opts.get(k,"")) == str(opts_norm.get(k,"")))
            if same <= 1:  # 明显不一致，回退
                gold = robust_gold_fields(item)

        prompt = format_prompt(question, opts_norm)
        pred, full_output = infer_choice_logits(model, tokenizer, prompt, abcd_ids)

        is_correct = (pred == gold and gold != "")
        if is_correct:
            correct += 1
        total += 1

        full_results.append({
            "idx": idx + 1,
            "question": question,
            "options": opts_norm,
            "gold": gold,
            "pred": pred,
            "output": full_output.strip(),
            "correct": is_correct
        })

    # 诊断输出
    empty_gold = sum(1 for r in full_results if r["gold"] == "")
    empty_pred = sum(1 for r in full_results if r["pred"] == "")
    print(f"empty gold: {empty_gold}, empty pred: {empty_pred}, not_found_in_map: {not_found_in_map}")

    # 分布 & 混淆矩阵
    gold_list = [r["gold"] for r in full_results if r["gold"] != ""]
    pred_list = [r["pred"] for r in full_results if r["pred"] != ""]
    print("gold dist:", Counter(gold_list))
    print("pred dist:", Counter(pred_list))
    cm = defaultdict(lambda: defaultdict(int))
    for r in full_results:
        g, p = r["gold"], r["pred"]
        if g and p:
            cm[g][p] += 1
    print("confusion (gold->pred):")
    for g in ["A","B","C","D"]:
        row = {p: cm[g][p] for p in ["A","B","C","D"]}
        print(g, row)

    acc = (correct / total) if total > 0 else 0.0
    print(f"=== 准确率：{acc:.2%}（{correct}/{total}）===")
    
    # 保存详细结果到文件
    result_filename = f"results_{os.path.basename(test_path).replace('.jsonl', '')}.json"
    with open(result_filename, "w", encoding="utf-8") as f:
        json.dump({
            "dataset": test_path,
            "accuracy": acc,
            "correct": correct,
            "total": total,
            "details": full_results
        }, f, ensure_ascii=False, indent=2)
    
    return acc, correct, total

# ========= 主流程 =========
if __name__ == "__main__":
    print("=== 开始评估测试集准确率 ===")
    model, tokenizer = load_finetuned_model()

    # 收集 A/B/C/D 的单 token 变体 id
    A_IDS = _letter_token_variants(tokenizer, "A")
    B_IDS = _letter_token_variants(tokenizer, "B")
    C_IDS = _letter_token_variants(tokenizer, "C")
    D_IDS = _letter_token_variants(tokenizer, "D")
    ABCD_IDS = {"A": A_IDS, "B": B_IDS, "C": C_IDS, "D": D_IDS}
    print("variant ids count A/B/C/D:", len(A_IDS), len(B_IDS), len(C_IDS), len(D_IDS))

    # 评估所有数据集
    results = {}
    for test_path in TEST_PATHS:
        if os.path.exists(test_path):
            acc, correct, total = evaluate_dataset(model, tokenizer, test_path, ABCD_IDS)
            results[test_path] = {
                "accuracy": acc,
                "correct": correct,
                "total": total
            }
        else:
            print(f"警告: 测试路径不存在 {test_path}")
            results[test_path] = {"error": "文件不存在"}

    # 输出所有数据集的总结
    print("\n=== 所有数据集评估结果总结 ===")
    for path, res in results.items():
        if "error" in res:
            print(f"{os.path.basename(path)}: {res['error']}")
        else:
            print(f"{os.path.basename(path)}: 准确率 {res['accuracy']:.2%} ({res['correct']}/{res['total']})")
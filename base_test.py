import os
import json
import re
from tqdm import tqdm
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# ==== 环境变量设置 ====
os.environ["HF_HOME"] = r"C:/chatglm_models"
os.environ["TEMP"] = r"C:/temp"

# ==== 4bit 量化配置 ====
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16
)

# ==== 加载原始 ChatGLM3 模型 ====
def load_base_model():
    model = AutoModelForCausalLM.from_pretrained(
        "THUDM/chatglm3-6b",
        trust_remote_code=True,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.float16
    )
    tokenizer = AutoTokenizer.from_pretrained(
        "THUDM/chatglm3-6b",
        trust_remote_code=True,
        cache_dir="C:/chatglm_models"
    )
    return model.eval(), tokenizer

# ==== 构造 Prompt ====
def format_prompt(question, options):
    prompt = f"问：{question.strip()}\n"
    for key in ["A", "B", "C", "D"]:
        prompt += f"{key}. {options[key]}\n"
    prompt += "请直接回答正确选项的字母。\n答："
    return prompt

# ==== 稳定提取 A/B/C/D 选项 ====
def extract_choice(text):
    match = re.search(r"\b([ABCD])\b", text.upper())
    if match:
        return match.group(1)
    return "?"

# ==== 使用 generate 推理 ====
def infer_choice(model, tokenizer, prompt):
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    outputs = model.generate(
        **inputs,
        max_length=512,
        do_sample=False
    )
    full_response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    answer = extract_choice(full_response.replace(prompt, "").strip())
    return answer, full_response

# ==== 主流程 ====
if __name__ == "__main__":
    print("=== 使用原始 ChatGLM3 模型评估测试集准确率 ===")
    model, tokenizer = load_base_model()

    test_path = "my data/test/1_1000.jsonl"
    with open(test_path, "r", encoding="utf-8") as f:
        test_data = [json.loads(line) for line in f]

    correct = 0
    total = 0

    for idx, item in enumerate(tqdm(test_data)):
        question = item["question"]
        options = item["options"]
        gold = item["answer_idx"].strip().upper()

        prompt = format_prompt(question, options)
        pred, raw_output = infer_choice(model, tokenizer, prompt)

        if idx < 5:
            print(f"\n【题目】{question}")
            print(f"【模型输出】{raw_output.strip()}")
            print(f"【预测选项】{pred} | 【正确答案】{gold}")

        if pred == gold:
            correct += 1
        total += 1

    acc = correct / total if total > 0 else 0
    print(f"\n=== 原始模型准确率：{acc:.2%}（{correct}/{total}）===")

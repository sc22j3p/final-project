import os
import json
from tqdm import tqdm
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
from rouge_score import rouge_scorer


# ========== 环境变量 ==========
os.environ["HF_HOME"] = r"C:/chatglm_models"
os.environ["TEMP"] = r"C:/temp"

# ========== 量化配置 ==========
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16
)

# ========== 加载模型 ==========
def load_model():
    base_model = AutoModelForCausalLM.from_pretrained(
        "THUDM/chatglm3-6b",
        trust_remote_code=True,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.float16
    )
    model = PeftModel.from_pretrained(
        base_model,
        "./chatglm3-lora-final-1-3"
    )
    tokenizer = AutoTokenizer.from_pretrained(
        "THUDM/chatglm3-6b",
        trust_remote_code=True,
        cache_dir=os.environ["HF_HOME"]
    )
    return model.eval(), tokenizer

# ========== 构建Prompt ==========
def build_prompt(conversation):
    lines = []
    for msg in conversation:
        role = "问" if msg["role"] == "user" else "答"
        content = msg["content"].strip()
        lines.append(f"{role}：{content}")
    return "\n".join(lines[:-1]) + "\n答："  # 只留最后一轮回答作为生成目标

# ========== 生成模型回答 ==========
def generate_answer(model, tokenizer, prompt):
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    outputs = model.generate(
        **inputs,
        max_length=512,
        temperature=0.7,
        top_p=0.9,
        do_sample=True
    )
    full_output = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return full_output.replace(prompt, "").strip()

# ========== 主评估流程 ==========
if __name__ == "__main__":
    print("=== 开始医疗问答模型测试 ===")
    model, tokenizer = load_model()

    test_file = "my data/rouge/test_1.jsonl"  # 测试集路径
    with open(test_file, "r", encoding="utf-8") as f:
        test_data = [json.loads(line) for line in f]

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    scores = []

    for idx, item in enumerate(tqdm(test_data)):
        conversation = item["conversation"]
        prompt = build_prompt(conversation)
        ref_answer = conversation[-1]["content"].strip()  # 最后一条是标准回答
        gen_answer = generate_answer(model, tokenizer, prompt)

        score = scorer.score(ref_answer, gen_answer)
        rouge_l_fmeasure = score['rougeL'].fmeasure
        scores.append(rouge_l_fmeasure)

        if idx < 3:  # 打印前3条样例
            print(f"\n【输入】:\n{prompt}")
            print(f"【参考答案】：{ref_answer}")
            print(f"【模型输出】：{gen_answer}")
            print(f"【ROUGE-L】：{rouge_l_fmeasure:.4f}")

    # ===== 平均分输出 =====
    avg_rouge_l = sum(s for s in scores) / len(scores)
    print(f"\n=== 平均 ROUGE-L 得分：{avg_rouge_l:.4f} ===")

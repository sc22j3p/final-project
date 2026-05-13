# -*- coding: utf-8 -*-
import os
import json
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

# ========= 环境变量（与 objective_test.py 一致）=========
os.environ.setdefault("HF_HOME", r"C:/chatglm_models")
os.environ.setdefault("TEMP",    r"C:/temp")

# ========= 可配置路径 =========
BASE_MODEL_ID = "THUDM/chatglm3-6b"
MODEL_DIR     = r"model/chatglm3-lora-final-8-1"   # 你的 LoRA 模型文件夹路径（注意修改）
DATA_DIR      = "./data"                       # 存放数据文件的目录
OUTPUT_DIR    = "./outputs"                     # 生成结果保存目录
FORCE         = False                            # 是否强制重新生成（True/False）

# 要处理的数据文件列表（根据你的实际文件名修改）
DATA_FILES = [
    "1_100.jsonl",
    "2_100.jsonl",
    "3_100.jsonl",
    "4_100.jsonl",
    "5_100.jsonl",
    "6_100.jsonl",
    "7_100.jsonl",
    "8_100.jsonl"
]

# ========= 量化配置 =========
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16
)

def load_model_and_tokenizer():
    """加载基础模型和LoRA权重"""
    print(f"正在加载基础模型 {BASE_MODEL_ID} ...")
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        trust_remote_code=True,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.float16,
        offload_folder="./offload"
    )

    # 将 MODEL_DIR 转换为绝对路径，避免 Peft 的路径校验问题
    model_path = os.path.abspath(MODEL_DIR)
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"LoRA模型路径不存在: {model_path}")
    print(f"正在加载LoRA模型 {model_path} ...")
    model = PeftModel.from_pretrained(
        base_model,
        model_path,
        offload_folder="./offload"
    )
    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL_ID,
        trust_remote_code=True,
        cache_dir=os.environ.get("HF_HOME")
    )
    model.eval()
    return model, tokenizer

def build_prompt(conversation):
    """将对话转换为模型输入的prompt格式"""
    lines = []
    for msg in conversation:
        role = "问" if msg["role"] == "user" else "答"
        content = msg["content"].strip()
        lines.append(f"{role}：{content}")
    # 拼接所有对话轮次，只留最后一轮的回答作为生成目标
    return "\n".join(lines[:-1]) + "\n答："

def generate_answer(model, tokenizer, prompt, max_length=512):
    """生成模型的回答"""
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    outputs = model.generate(
        **inputs,
        max_length=max_length,
        temperature=0.7,
        top_p=0.9,
        do_sample=True
    )
    full_output = tokenizer.decode(outputs[0], skip_special_tokens=True)
    # 去除prompt部分，只保留模型生成的内容
    return full_output.replace(prompt, "").strip()

def main():
    # 创建输出目录
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 从模型路径中提取模型名（最后一级文件夹名）
    model_name = os.path.basename(os.path.normpath(MODEL_DIR))

    # 加载模型（只需加载一次，供所有数据文件使用）
    model, tokenizer = load_model_and_tokenizer()

    # 处理每个数据文件
    for data_file in DATA_FILES:
        data_path = os.path.join(DATA_DIR, data_file)
        if not os.path.exists(data_path):
            print(f"警告：数据文件 {data_path} 不存在，跳过")
            continue

        # 从文件名提取专业名（不含扩展名）
        specialty = os.path.splitext(data_file)[0]

        # 输出文件路径
        output_file = os.path.join(OUTPUT_DIR, f"{model_name}_{specialty}.jsonl")
        if os.path.exists(output_file) and not FORCE:
            print(f"输出文件 {output_file} 已存在，跳过（如需重新生成请设置 FORCE=True）")
            continue

        # 加载数据
        print(f"正在加载数据 {data_path} ...")
        with open(data_path, "r", encoding="utf-8") as f:
            data = [json.loads(line) for line in f]
        print(f"共 {len(data)} 条样本，开始生成...")

        # 生成并保存
        with open(output_file, "w", encoding="utf-8") as out_f:
            for item in tqdm(data, desc=f"生成 {specialty}"):
                conversation = item["conversation"]
                prompt = build_prompt(conversation)
                ref_answer = conversation[-1]["content"].strip()
                gen_answer = generate_answer(model, tokenizer, prompt)

                out_f.write(json.dumps({
                    "specialty": specialty,
                    "model": model_name,
                    "prompt": prompt,
                    "ref_answer": ref_answer,
                    "model_answer": gen_answer
                }, ensure_ascii=False) + "\n")
                out_f.flush()

        print(f"完成：{output_file}")

    print("\n所有数据文件处理完毕！")

if __name__ == "__main__":
    main()
import os
os.environ["HF_HOME"] = r"C:/chatglm_models"
os.environ["TEMP"] = r"C:/temp"

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

def load_base_model():
    model = AutoModelForCausalLM.from_pretrained(
        "THUDM/chatglm3-6b",
        trust_remote_code=True,
        device_map="auto",
        torch_dtype=torch.float16,
        load_in_4bit=True
    )
    tokenizer = AutoTokenizer.from_pretrained(
        "THUDM/chatglm3-6b",
        trust_remote_code=True
    )
    return model, tokenizer

def generate_response(model, tokenizer, prompt):
    formatted_prompt = f"问：{prompt}\n答："
    response, _ = model.chat(
        tokenizer,
        formatted_prompt,
        history=[],
        max_length=2048,
        temperature=0.7,
        top_p=0.9
    )
    return response.strip()

if __name__ == "__main__":
    print("=== 原始模型测试 ===")
    model, tokenizer = load_base_model()
    
    questions = [
        "我已经咳嗽两三个星期了，没有发烧，但总觉得喉咙痒、有痰，这会是什么原因引起的？需要做什么检查吗",
        "我最近一两个月总是吃完饭后就觉得上腹部隐隐作痛，有时候还会反酸水。我想问一下，这大概可能是什么问题？需不需要做胃镜检查"
    ]
    
    for idx, q in enumerate(questions, 1):
        answer = generate_response(model, tokenizer, q)
        print(f"\n问题 {idx}: {q}")
        print(f"[原始模型回答]\n{answer}")
        print("-" * 60)
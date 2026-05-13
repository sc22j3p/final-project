import os
os.environ["HF_HOME"] = r"C:/chatglm_models"
os.environ["TEMP"] = r"C:/temp"

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

def load_finetuned_model():
    # 调整量化配置
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        llm_int8_enable_fp32_cpu_offload=True  # 新增关键参数
    )

    # 显式指定设备映射
    device_map = "auto"

    # 加载基础模型
    base_model = AutoModelForCausalLM.from_pretrained(
        "THUDM/chatglm3-6b",
        trust_remote_code=True,
        device_map="auto",
        quantization_config=bnb_config,
        torch_dtype=torch.float16
    )   

    # 加载LoRA适配器
    model = PeftModel.from_pretrained(
        base_model,
        "./chatglm3-lora-train-1/checkpoint-10000",
        device_map="auto"
    )
    
    return model, AutoTokenizer.from_pretrained("THUDM/chatglm3-6b", trust_remote_code=True)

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
    print("=== 微调模型测试 ===")
    model, tokenizer = load_finetuned_model()
    
    questions = [
        "我已经咳嗽两三个星期了，没有发烧，但总觉得喉咙痒、有痰，这会是什么原因引起的？需要做什么检查吗",
        "我最近一两个月总是吃完饭后就觉得上腹部隐隐作痛，有时候还会反酸水。我想问一下，这大概可能是什么问题？需不需要做胃镜检查"
    ]
    
    for idx, q in enumerate(questions, 1):
        answer = generate_response(model, tokenizer, q)
        print(f"\n问题 {idx}: {q}")
        print(f"[微调模型回答]\n{answer}")
        print("-" * 60)
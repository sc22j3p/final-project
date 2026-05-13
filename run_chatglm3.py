# -*- coding: utf-8 -*- 
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
    BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model, PeftModel, PeftConfig  # 新增PeftModel和PeftConfig
from datasets import load_dataset
import torch
import os
import matplotlib.pyplot as plt  # 新增绘图库
import shutil  # 新增用于删除文件夹的库
import json  # 用于处理JSON文件

# ===== 1. 环境配置 ===== 
os.environ["HF_HOME"] = r"C:/chatglm_models"
os.environ["TEMP"] = r"C:/temp"
torch.backends.cuda.matmul.allow_tf32 = True

# ===== 2. 设置继续训练的路径 =====
# 请在这里填写你之前训练好的模型路径
RESUME_FROM_CHECKPOINT = "./chatglm3-lora-train-1/checkpoint-12500"  # 例如: "./chatglm3-lora-train-1-2/checkpoint-500"

# ===== 3. 量化配置 =====
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16
)

# ===== 4. 模型加载 =====
# 加载tokenizer - 始终从基础模型加载
tokenizer = AutoTokenizer.from_pretrained(
    "THUDM/chatglm3-6b",
    trust_remote_code=True,
    cache_dir=os.environ["HF_HOME"]
)

# 检查是否有已训练的模型需要加载
if RESUME_FROM_CHECKPOINT and os.path.exists(RESUME_FROM_CHECKPOINT):
    print(f"从检查点恢复训练: {RESUME_FROM_CHECKPOINT}")
    
    # 检查是否有adapter_config.json文件
    adapter_config_path = os.path.join(RESUME_FROM_CHECKPOINT, "adapter_config.json")
    if os.path.exists(adapter_config_path):
        print("找到adapter_config.json文件，使用PeftModel加载")
        # 首先加载基础模型
        base_model = AutoModelForCausalLM.from_pretrained(
            "THUDM/chatglm3-6b",
            trust_remote_code=True,
            quantization_config=bnb_config,
            device_map="auto",
            cache_dir=os.environ["HF_HOME"],
            torch_dtype=torch.float16
        )
        
        # 然后加载LoRA适配器
        model = PeftModel.from_pretrained(
            base_model, 
            RESUME_FROM_CHECKPOINT,
            is_trainable=True
        )
    else:
        print("未找到adapter_config.json文件，尝试直接加载模型")
        # 尝试直接加载模型
        model = AutoModelForCausalLM.from_pretrained(
            RESUME_FROM_CHECKPOINT,
            trust_remote_code=True,
            quantization_config=bnb_config,
            device_map="auto",
            cache_dir=os.environ["HF_HOME"],
            torch_dtype=torch.float16
        )
else:
    print("从头开始训练新模型")
    # 直接从基础模型加载，不加载任何预训练LoRA权重
    model = AutoModelForCausalLM.from_pretrained(
        "THUDM/chatglm3-6b",
        trust_remote_code=True,
        quantization_config=bnb_config,
        device_map="auto",
        cache_dir=os.environ["HF_HOME"],
        torch_dtype=torch.float16
    )

# ===== 5. LoRA配置 =====
# 只有当从头开始训练时才需要配置新的LoRA
if not (RESUME_FROM_CHECKPOINT and os.path.exists(RESUME_FROM_CHECKPOINT)):
    lora_config = LoraConfig(
        r=16,                              # 秩大小
        lora_alpha=64,                    # 缩放因子
        target_modules=["query_key_value"], # GLM3核心模块
        lora_dropout=0.1,
        bias="none",
        task_type="CAUSAL_LM"
    )
    model = get_peft_model(model, lora_config)

model.gradient_checkpointing_enable() # 梯度检查点
model.print_trainable_parameters()    # 打印可训练参数（应≈0.03%）

# ===== 6. 数据预处理 =====
def format_conversation(example):
    text = []
    for msg in example["conversation"]:
        if msg["role"] == "user":
            text.append(f"问：{msg['content'].strip()}")
        else:  # assistant
            text.append(f"答：{msg['content'].strip()}")
    joined = "\n".join(text)
    return {"text": joined}

# 加载数据集
dataset = load_dataset(
    "json",
    data_files=os.path.abspath(r"my data/rouge/test_1.jsonl"),
    split="train"
)
dataset = dataset.map(format_conversation)

# ===== 7. 分词处理 =====
def tokenize_function(examples):
    # 先对文本进行分词，不进行填充
    tokenized = tokenizer(
        examples["text"],
        truncation=True,
        max_length=256,
        add_special_tokens=False
    )
    return tokenized

# 移除原始列
tokenized_datasets = dataset.map(
    tokenize_function,
    batched=True,
    remove_columns=dataset.column_names  # 移除所有原始列
)

# 创建数据收集器，负责动态填充
data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False,
    pad_to_multiple_of=8  # 可选，提高GPU效率
)

# ===== 8. 训练配置 =====
training_args = TrainingArguments(
    output_dir="./chatglm3-lora-train-1-3",  # 使用新的输出目录
    overwrite_output_dir=True,
    num_train_epochs=8,  # 减少训练轮数
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    learning_rate=5e-6,  # 大幅降低学习率
    optim="adamw_torch",
    fp16=True,
    logging_steps=50,
    save_strategy="steps",
    save_steps=500,
    remove_unused_columns=False,
    max_grad_norm=1.0,  # 添加梯度裁剪，限制梯度范数
    max_steps=17500,  # 减少训练步数
)

# ===== 9. 启动训练 =====
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets,
    data_collator=data_collator,
)

# ===== 10. 新增功能模块 =====
def plot_training_loss(trainer):
    """绘制训练损失曲线"""
    loss_values = [log['loss'] for log in trainer.state.log_history if 'loss' in log]
    
    plt.figure(figsize=(10, 5))
    plt.plot(loss_values, 'b-o', linewidth=2, markersize=5)
    plt.title("Training Loss Progress")
    plt.xlabel("Training Steps")
    plt.ylabel("Loss")
    plt.grid(True)
    plt.savefig("./training_loss.png")
    print("训练损失曲线已保存为 training_loss.png")

def test_generation(model, tokenizer, questions):
    """生成测试函数"""
    model.eval()
    for q in questions:
        prompt = f"问：{q}\n答："
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        
        outputs = model.generate(
            **inputs,
            max_length=256,
            temperature=0.7,
            top_p=0.9,
            do_sample=True
        )
        
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        print(f"[测试] 问题：{q}\n生成回答：{response[len(prompt):]}\n{'-'*50}")

# ===== 主执行流程 =====
if __name__ == "__main__":
    # 解决优化器状态不匹配的问题
    if RESUME_FROM_CHECKPOINT and os.path.exists(RESUME_FROM_CHECKPOINT):
        # 删除可能导致问题的状态文件
        optimizer_path = os.path.join(RESUME_FROM_CHECKPOINT, "optimizer.pt")
        scheduler_path = os.path.join(RESUME_FROM_CHECKPOINT, "scheduler.pt")
        rng_path = os.path.join(RESUME_FROM_CHECKPOINT, "rng_state.pth")  # 新增
        
        if os.path.exists(optimizer_path):
            os.remove(optimizer_path)
            print("已删除旧的优化器状态文件")
        if os.path.exists(scheduler_path):
            os.remove(scheduler_path)
            print("已删除旧的学习率调度器状态文件")
        if os.path.exists(rng_path):  # 新增
            os.remove(rng_path)
            print("已删除旧的随机数生成器状态文件")
    
    # 原有训练流程
    print("===== 开始低显存训练 =====")
    trainer.train(resume_from_checkpoint=RESUME_FROM_CHECKPOINT)
    
    # 绘制损失曲线
    plot_training_loss(trainer)

    # 保存当前 LoRA 模型权重
    trainer.save_model("./chatglm3-lora-final-1-3")

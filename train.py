# -*- coding: utf-8 -*-
# ---------- 在任何 import 之前清环境变量 ----------
import os
if os.environ.get("BNB_CUDA_VERSION"):
    try:
        os.environ.pop("BNB_CUDA_VERSION")
        print("[Patch] Cleared env BNB_CUDA_VERSION.")
    except Exception:
        os.environ["BNB_CUDA_VERSION"] = ""
        print("[Patch] Set BNB_CUDA_VERSION=''.")

# ---------- 固定配置（按需修改） ----------
os.environ.setdefault("HF_HOME", r"C:/chatglm_models")
os.environ.setdefault("TEMP",    r"C:/temp")

BASE_MODEL_ID = "THUDM/chatglm3-6b"
LORA_PATH     = r"./chatglm3-lora-train-1/checkpoint-12500"   # 续训时填 checkpoint 目录，否则填空字符串或 None
TRAIN_FILE    = r"keguan/data/1_100.jsonl"                 # 对话数据文件（jsonl 格式）
OUTPUT_DIR    = r"./chatglm3-lora-final-1-2"

EPOCHS = 15
LEARNING_RATE = 1e-4
BATCH_SIZE = 1
GRAD_ACCUM = 8
MAX_LENGTH = 512               # 对话需要更长上下文，原 256 可能不够
VAL_RATIO = 0.20
PATIENCE  = 2

WARMUP_STEPS   = 20
lr_scheduler_type = "cosine"
WEIGHT_DECAY  = 0.001
LOGGING_STEPS = 10
SEED          = 42

USE_4BIT            = True
# 以下两个选项对对话任务无意义，保留但不再使用
AUGMENT_SHUFFLE_OPS = True
USE_MULTI_PROMPTS   = True

# ---------- 常规 import ----------
import json, math, random, re
from typing import Dict, List, Any, Tuple
import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm import tqdm
import matplotlib.pyplot as plt
from datasets import load_dataset
from collections import Counter

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback,
    default_data_collator,
    LogitsProcessor,
)
from peft import (
    PeftModel,
    PeftConfig,
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
)

# 为避免作用域问题，顶层获取 BitsAndBytesConfig（若存在）
try:
    import transformers as _tfm
    BNBConfig = getattr(_tfm, "BitsAndBytesConfig", None)
except Exception:
    BNBConfig = None

# ---------- 工具 ----------
def set_seed(seed: int = 42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
torch.backends.cuda.matmul.allow_tf32 = True

# ---------- 自动检测 LoRA 目标层 ----------
def detect_target_modules(model):
    candidates = [
        "query_key_value",
        "dense",
        "dense_h_to_4h",
        "dense_4h_to_h",
        "o_proj", "q_proj", "k_proj", "v_proj"
    ]
    names = [n for n, _ in model.named_modules()]
    found = []
    for c in candidates:
        if any(c in n for n in names):
            found.append(c)
    return found or ["query_key_value", "dense"]

# ---------- 训练曲线 ----------
def plot_training_loss(trainer, out_path: str):
    losses = [l["loss"] for l in trainer.state.log_history if isinstance(l, dict) and "loss" in l]
    if not losses:
        print("未捕获到 loss 日志（可能 logging_steps 太大或训练未开始）")
        return
    import matplotlib.pyplot as plt
    plt.figure(figsize=(10,4.5))
    plt.plot(losses, linewidth=2)
    plt.title("Training Loss Progress")
    plt.xlabel("Logging Step")
    plt.ylabel("Loss")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_path)
    print(f"训练损失曲线已保存：{out_path}")

# ---------- 新增对话数据集类 ----------
class ConversationDataset(Dataset):
    """从 conversation 字段构建 (prompt + answer) 输入，仅对 answer 部分计算损失"""
    def __init__(self, data: List[Dict[str, Any]], tokenizer, max_length: int = 512):
        self.data = data
        self.tok = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx: int):
        ex = self.data[idx]
        conv = ex["conversation"]
        # 假设 conversation 始终为 [user, assistant]
        user_text = conv[0]["content"].strip()
        assistant_text = conv[1]["content"].strip()

        # 构造 prompt 部分（不含答案）
        prompt = f"问：{user_text}\n答："
        full_text = prompt + assistant_text

        # 分词（包含 padding 和 truncation）
        enc = self.tok(
            full_text,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt"
        )
        input_ids = enc["input_ids"][0]
        attention_mask = enc["attention_mask"][0]

        # 计算 prompt 部分的 token 长度（不加特殊符，与 full_text 中前缀一致）
        prompt_ids = self.tok(prompt, add_special_tokens=False)["input_ids"]
        prompt_len = len(prompt_ids)

        labels = input_ids.clone()
        labels[:prompt_len] = -100   # prompt 部分不参与损失计算

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

# ================== 主流程 ==================
def main():
    set_seed(SEED)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("OUTPUT_DIR(abs):", os.path.abspath(OUTPUT_DIR))

    # Tokenizer
    base_model_id = BASE_MODEL_ID
    if (not base_model_id) and LORA_PATH:
        peft_cfg = PeftConfig.from_pretrained(LORA_PATH)
        base_model_id = peft_cfg.base_model_name_or_path

    tok = AutoTokenizer.from_pretrained(base_model_id, trust_remote_code=True, cache_dir=os.environ.get("HF_HOME"))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # 4-bit 量化
    use_4bit_flag = USE_4BIT
    quant_cfg = None
    if use_4bit_flag:
        if BNBConfig is None:
            print("[WARN] transformers 中未找到 BitsAndBytesConfig，回退非量化。")
            use_4bit_flag = False
        else:
            try:
                quant_cfg = BNBConfig(
                    load_in_4bit=True,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16
                )
                import bitsandbytes as bnb
                _ = bnb.functional.quantize_4bit
                print("[BNB] 4-bit quantization enabled.")
            except Exception as e:
                print("[WARN] bitsandbytes 4-bit 不可用，回退非量化：", e)
                quant_cfg = None
                use_4bit_flag = False

    # 加载基础模型
    base = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        trust_remote_code=True,
        device_map="auto",
        cache_dir=os.environ.get("HF_HOME"),
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        quantization_config=quant_cfg
    )

    # QLoRA/k-bit 训练前的准备
    base.config.use_cache = False
    base.gradient_checkpointing_enable()
    base = prepare_model_for_kbit_training(base)

    # LoRA：继续训练或新建
    if LORA_PATH and os.path.isdir(LORA_PATH):
        print(f"从已有 LoRA 继续训练: {LORA_PATH}")
        model = PeftModel.from_pretrained(base, LORA_PATH, is_trainable=True)
    else:
        print("未提供有效 LORA_PATH，创建新 LoRA 适配器（r=32, alpha=64, dropout=0.1）")
        target = detect_target_modules(base)
        print("[LoRA] target_modules =", target)
        lora_cfg = LoraConfig(
            r=32,
            lora_alpha=64,
            lora_dropout=0.1,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=target
        )
        model = get_peft_model(base, lora_cfg)

    try: model.print_trainable_parameters()
    except: pass

    # 读取对话数据
    ext = os.path.splitext(TRAIN_FILE)[-1].lower()
    if ext not in [".json", ".jsonl"]:
        raise ValueError("TRAIN_FILE 仅支持 .json/.jsonl")

    raw = load_dataset("json", data_files=TRAIN_FILE, split="train")
    all_examples = []
    bad_cnt = 0
    for ex in raw:
        ex = dict(ex)
        conv = ex.get("conversation")
        if conv and isinstance(conv, list) and len(conv) == 2:
            # 可选的字段检查，确保 role 正确
            if conv[0].get("role") == "user" and conv[1].get("role") == "assistant":
                all_examples.append(ex)
            else:
                # 如果格式不符但依然想保留，可放宽条件
                all_examples.append(ex)
        else:
            bad_cnt += 1
    print(f"[Clean] usable={len(all_examples)} | dropped(bad format)={bad_cnt}")

    # 随机切分训练/验证集（不再分层）
    random.shuffle(all_examples)
    val_size = int(len(all_examples) * VAL_RATIO)
    val_list = all_examples[:val_size]
    train_list = all_examples[val_size:]
    print(f"Train: {len(train_list)} | Val: {len(val_list)}")

    # 创建数据集
    train_ds = ConversationDataset(train_list, tok, MAX_LENGTH)
    val_ds   = ConversationDataset(val_list,   tok, MAX_LENGTH)

    # 精度选择
    use_cuda = torch.cuda.is_available()
    cc_major = torch.cuda.get_device_capability(0)[0] if use_cuda else 0
    prefer_bf16 = use_cuda and cc_major >= 8
    fp16_flag = use_cuda and (not prefer_bf16)
    bf16_flag = use_cuda and prefer_bf16
    print(f"[Precision] fp16={fp16_flag}, bf16={bf16_flag}, cc_major={cc_major}")

    steps_per_epoch = max(1, math.ceil(len(train_ds) / (BATCH_SIZE * max(1, GRAD_ACCUM))))
    print(f"~Steps per epoch: {steps_per_epoch}")

    # 训练参数（保持原样，不中途评估，不保存中间 checkpoint）
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        overwrite_output_dir=True,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=max(1, BATCH_SIZE*2),
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LEARNING_RATE,
        warmup_steps=WARMUP_STEPS,
        weight_decay=WEIGHT_DECAY,
        logging_steps=LOGGING_STEPS,

        evaluation_strategy="no",
        save_strategy="no",
        load_best_model_at_end=False,

        fp16=fp16_flag,
        bf16=bf16_flag,
        report_to=[],
        dataloader_num_workers=2,
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=None,      # 训练时不评估
        tokenizer=tok,
        data_collator=default_data_collator,
        callbacks=[]
    )

    # 训练
    print("===== 开始训练 =====")
    trainer.train()

    # 曲线 & 保存
    plot_training_loss(trainer, os.path.join(OUTPUT_DIR, "training_loss.png"))
    print("保存 LoRA 适配器到：", OUTPUT_DIR)
    model.save_pretrained(OUTPUT_DIR)
    tok.save_pretrained(OUTPUT_DIR)

    # 可选：生成一个简单示例验证（原评测已不适用，这里给出一个示例）
    print("\n===== 生成示例 =====")
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    # 从验证集中取一条数据
    if len(val_list) > 0:
        sample = val_list[0]
        user_q = sample["conversation"][0]["content"].strip()
        prompt = f"问：{user_q}\n答："
        inputs = tok(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=128,
                do_sample=True,
                temperature=0.7,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id
            )
        response = tok.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
        print("用户问题:", user_q)
        print("模型回答:", response)
        print("参考回答:", sample["conversation"][1]["content"].strip())

    print("\n训练完成，模型已保存。")

if __name__ == "__main__":
    main()
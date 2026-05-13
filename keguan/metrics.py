# -*- coding: utf-8 -*-
import torch
import jieba
import jieba.posseg as pseg
import re
import os
from rouge_score import rouge_scorer
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from bert_score import BERTScorer

# ---------- ROUGE-L ----------
rouge_scorer_obj = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)

def compute_rougeL(ref, hyp):
    if not ref or not hyp:
        return 0.0
    return rouge_scorer_obj.score(ref, hyp)['rougeL'].fmeasure

# ---------- BLEU ----------
smooth_fn = SmoothingFunction().method1
def compute_bleu(ref, hyp, weights=(0.25,0.25,0.25,0.25)):
    ref_tokens = list(jieba.cut(ref))
    hyp_tokens = list(jieba.cut(hyp))
    return sentence_bleu([ref_tokens], hyp_tokens, weights=weights, smoothing_function=smooth_fn)

# ---------- BERTScore ----------
device = 'cuda' if torch.cuda.is_available() else 'cpu'
# 注意：BERTScore 初始化使用 model_type 参数
bertscorer = BERTScorer(model_type='bert-base-chinese', lang="zh", device=device)

def compute_bertscore(ref, hyp):
    if not ref or not hyp:
        return 0.0
    P, R, F1 = bertscorer.score([hyp], [ref])
    return F1.item()

# ---------- 具体性得分 ----------
jieba_dict_path = os.path.join(os.path.dirname(jieba.__file__), 'dict.txt')
def load_word_freq(dict_path):
    freq = {}
    with open(dict_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                word = parts[0]
                try:
                    freq[word] = int(parts[1])
                except:
                    continue
    return freq
word_freq = load_word_freq(jieba_dict_path)

def content_word_density(text):
    if not isinstance(text, str) or not text:
        return 0
    words = pseg.cut(text)
    total = 0
    content = 0
    for word, flag in words:
        total += 1
        if flag and flag[0] in ['n', 'v', 'a', 'd']:
            content += 1
    return content / total if total > 0 else 0

def named_entity_density(text):
    if not isinstance(text, str) or not text:
        return 0
    words = pseg.cut(text)
    entity_count = 0
    for word, flag in words:
        if flag in ['nr', 'ns', 'nt', 'nz', 't', 'm']:
            entity_count += 1
    return entity_count / len(text) if len(text) > 0 else 0

def rare_word_ratio(text, threshold=1000):
    if not isinstance(text, str) or not text:
        return 0
    words = jieba.lcut(text)
    if not words:
        return 0
    rare_count = 0
    for w in words:
        freq = word_freq.get(w, 0)
        if freq < threshold:
            rare_count += 1
    return rare_count / len(words)

def modifier_density(text):
    if not isinstance(text, str) or not text:
        return 0
    words = pseg.cut(text)
    total = 0
    mod_count = 0
    for word, flag in words:
        total += 1
        if flag and flag[0] in ['a', 'd']:
            mod_count += 1
    return mod_count / total if total > 0 else 0

def imperative_sentence_ratio(text):
    if not isinstance(text, str) or not text:
        return 0
    sentences = re.split(r'[。！？]', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    if not sentences:
        return 0
    imperative_count = 0
    for sent in sentences:
        if re.search(r'(建议|不要|请|需要|可以|应该|必须|避免|忌)', sent):
            imperative_count += 1
    return imperative_count / len(sentences)

def specificity_score(text):
    if not isinstance(text, str) or not text:
        return 0
    cwd = content_word_density(text)
    ned = named_entity_density(text)
    rwr = rare_word_ratio(text)
    md = modifier_density(text)
    isr = imperative_sentence_ratio(text)
    score = (
        0.3 * cwd * 100 +
        0.2 * ned * 1000 +
        0.2 * rwr * 100 +
        0.1 * md * 100 +
        0.2 * isr * 100
    )
    return score
# utils.py
import nltk
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
from nltk.translate.meteor_score import meteor_score
from pycocoevalcap.cider.cider import Cider

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import cv2
import torch
import os

# NLTK 데이터 다운로드 (WordNet)
nltk.download('wordnet', quiet=True)

def compute_metrics(ref_dict, hyp_dict):
    """
    참조 캡션(Ground Truth)과 생성된 캡션(Hypothesis) 간의 유사도를 측정합니다.
    
    Args:
        ref_dict (dict): {filename: "reference caption"} 형태의 정답 딕셔너리
        hyp_dict (dict): {filename: "generated caption"} 형태의 예측 딕셔너리
        
    Returns:
        tuple: (BLEU-4, METEOR, CIDEr-D) 점수
    """
    print("\n[Metrics] 평가지표 계산 중...")
    
    # 1. BLEU-4 Score Calculation
    smoothie = SmoothingFunction().method4
    references = []
    hypotheses = []
    for f in hyp_dict:
        # BLEU는 참조 문장을 리스트의 리스트 형태로 받음 [[ref1, ref2], ...]
        references.append([ref_dict[f].split()])
        hypotheses.append(hyp_dict[f].split())
    bleu4 = corpus_bleu(references, hypotheses, smoothing_function=smoothie)

    # 2. METEOR Score Calculation
    scores = []
    for f in hyp_dict:
        ref_tokens = ref_dict[f].split()
        hyp_tokens = hyp_dict[f].split()
        scores.append(meteor_score([ref_tokens], hyp_tokens))
    meteor = sum(scores) / len(scores)

    # 3. CIDEr-D Score Calculation
    cider = Cider()
    cider_refs = {i: [ref_dict[f]] for i, f in enumerate(hyp_dict)}
    cider_hyps = {i: [hyp_dict[f]] for i, f in enumerate(hyp_dict)}
    cider_d, _ = cider.compute_score(cider_refs, cider_hyps)

    return bleu4, meteor, cider_d

def visualize_attention(image_path, words, alphas, save_path=None):
    """
    캡션 생성 과정에서의 Attention Map을 시각화합니다.
    각 단어가 생성될 때 모델이 이미지의 어느 영역에 집중했는지 히트맵으로 표현합니다.
    
    Args:
        image_path (str): 원본 이미지 파일 경로
        words (list): 생성된 단어들의 리스트
        alphas (torch.Tensor or list): 각 단어 생성 시점의 Attention 가중치
        save_path (str, optional): 시각화 결과 이미지를 저장할 경로
    """
    # 이미지 로드 및 리사이징 (224x224)
    image = Image.open(image_path).convert('RGB')
    image = image.resize([224, 224], Image.Resampling.LANCZOS)
    
    num_words = len(words)
    cols = 5
    rows = (num_words // cols) + 1
    
    plt.figure(figsize=(15, 5 * rows))
    
    for i in range(num_words):
        plt.subplot(rows, cols, i + 1)
        
        plt.text(0, 1, '%s' % (words[i]), color='black', backgroundcolor='white', fontsize=12)
        plt.imshow(image)
        
        # Attention 가중치(alpha) 처리
        if isinstance(alphas[i], torch.Tensor):
            alp_curr = alphas[i].cpu().detach().reshape(14, 14).numpy()
        else:
            alp_curr = np.array(alphas[i]).reshape(14, 14)

        # 14x14 히트맵을 원본 이미지 크기(224x224)로 확대 보간
        alp_img = cv2.resize(alp_curr, (224, 224))
        
        # 원본 이미지 위에 히트맵 오버레이 (Overlay)
        plt.imshow(alp_img, alpha=0.6, cmap='jet')
        plt.axis('off')
        
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path)
        print(f"📊 Visualization Saved: {save_path}")
    plt.show()

def save_attention_group(visualization_results, save_dir="./results"):
    """
    평가 과정에서 수집된 상위 샘플들의 Attention 결과를 하나의 통합 이미지로 저장합니다.
    주로 보고서 작성이나 빠른 결과 확인을 위해 사용됩니다.
    
    Args:
        visualization_results (list): [{'img_path': str, 'words': list, 'alphas': list}, ...] 형태의 리스트
        save_dir (str): 결과 이미지가 저장될 디렉토리
    """
    num_samples = len(visualization_results)
    if num_samples == 0:
        return

    # 캔버스 설정 (1행 N열)
    plt.figure(figsize=(20, 5))
    
    for idx, res in enumerate(visualization_results):
        plt.subplot(1, num_samples, idx + 1)
        
        image = Image.open(res['img_path']).convert('RGB').resize([224, 224])
        
        # 시각화할 대표 단어 인덱스 선정 (보통 두 번째 단어가 주어/핵심 객체인 경우가 많음)
        target_idx = min(1, len(res['words']) - 1)
        
        if isinstance(res['alphas'][target_idx], torch.Tensor):
            alp = res['alphas'][target_idx].cpu().detach().reshape(14, 14).numpy()
        else:
            alp = np.array(res['alphas'][target_idx]).reshape(14, 14)
            
        alp_img = cv2.resize(alp, (224, 224))
        
        plt.imshow(image)
        plt.imshow(alp_img, alpha=0.6, cmap='jet')
        
        caption_preview = ' '.join(res['words'][:4]) + "..."
        plt.title(f"Sample {idx+1}\n{caption_preview}", fontsize=10)
        plt.axis('off')

    plt.tight_layout()
    
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    save_path = os.path.join(save_dir, "group_analysis_report.png")
    plt.savefig(save_path)
    print(f"✅ Group Visualization Saved: {save_path}")
    plt.show()
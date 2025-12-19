# utils.py
import nltk
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
from nltk.translate.meteor_score import meteor_score
from pycocoevalcap.cider.cider import Cider

# [추가 기능 구현] Attention의 시각화 기능을 위한 라이브러리 import
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import cv2
import torch # alphas 텐서 처리를 위해 추가
import os # 파일 경로 관리를 위해 추가

# METEOR 평가에 필요한 데이터 다운로드
nltk.download('wordnet', quiet=True)

def compute_metrics(ref_dict, hyp_dict):
    """기존의 평가지표 계산 로직 (유지)"""
    print("\n[평가 시작] 평가지표 계산 중... (잠시만 기다려주세요)")
    
    # BLEU-4
    smoothie = SmoothingFunction().method4
    references = []
    hypotheses = []
    for f in hyp_dict:
        references.append([ref_dict[f].split()])
        hypotheses.append(hyp_dict[f].split())
    bleu4 = corpus_bleu(references, hypotheses, smoothing_function=smoothie)

    # METEOR
    scores = []
    for f in hyp_dict:
        ref_tokens = ref_dict[f].split()
        hyp_tokens = hyp_dict[f].split()
        scores.append(meteor_score([ref_tokens], hyp_tokens))
    meteor = sum(scores) / len(scores)

    # CIDEr-D
    cider = Cider()
    cider_refs = {i: [ref_dict[f]] for i, f in enumerate(hyp_dict)}
    cider_hyps = {i: [hyp_dict[f]] for i, f in enumerate(hyp_dict)}
    cider_d, _ = cider.compute_score(cider_refs, cider_hyps)

    return bleu4, meteor, cider_d

# 어텐션 시각화 함수 정식 추가(지금 모델이 어디를 보고있는가)
def visualize_attention(image_path, words, alphas, save_path=None):
    """
    [기능] 단어 생성 시의 Attention Map을 이미지 위에 Overlay 시킴
    정량적 점수(BLEU) 외에 모델이 '무엇을 보고 있는지' 정성적으로 진단 가능
    
    Args:
        image_path: 원본 이미지 파일 경로.
        words: 생성된 단어 리스트.
        alphas: 각 단어별 어텐션 가중치 (Tensor 또는 list).
        save_path: 결과 이미지를 저장할 경로.
    """
    # [수정 사항] 이미지 로드 및 전처리 (LANCZOS 필터로 품질 유지)
    image = Image.open(image_path).convert('RGB')
    image = image.resize([224, 224], Image.Resampling.LANCZOS)
    
    num_words = len(words)
    cols = 5
    rows = (num_words // cols) + 1
    
    # 시각화 캔버스 설정
    plt.figure(figsize=(15, 5 * rows))
    
    for i in range(num_words):
        plt.subplot(rows, cols, i + 1)
        # 생성된 단어 표시
        plt.text(0, 1, '%s' % (words[i]), color='black', backgroundcolor='white', fontsize=12)
        plt.imshow(image)
        
        # 입력받은 alphas가 텐서일 경우 넘파이로 변환하여 처리
        if isinstance(alphas[i], torch.Tensor):
            alp_curr = alphas[i].cpu().detach().reshape(14, 14).numpy()
        else:
            alp_curr = np.array(alphas[i]).reshape(14, 14)

        # 14x14 Alpha를 224x224 이미지 크기로 확대 보간
        alp_img = cv2.resize(alp_curr, (224, 224))
        
        # 어텐션 가중치를 색상 맵(jet)으로 변환하여 이미지 위에 겹침
        plt.imshow(alp_img, alpha=0.6, cmap='jet')
        plt.axis('off')
        
    plt.tight_layout()
    
    # 결과 저장 및 출력
    if save_path:
        plt.savefig(save_path)
        print(f"📊 어텐션 시각화 결과 저장 완료: {save_path}")
    plt.show()

# ----------------------------------------------------------------------
# [추가 기능 구현] 여러 장(5장)의 시각화 결과를 하나의 그룹으로 묶어서 저장하는 기능
# ----------------------------------------------------------------------
def save_attention_group(visualization_results, save_dir="./results"):
    """
    [기능] 평가 시 생성된 상위 5개 이미지의 핵심 어텐션을 하나의 가로형 Grid로 묶어 저장합니다.
    [Google 스타일 주석] 바꾼 부분은 아니며, 효율적인 결과 보고를 위해 새롭게 추가된 함수입니다.
    """
    num_samples = len(visualization_results)
    if num_samples == 0:
        return

    # 가로로 나란히 배치하기 위한 설정 (1행 num_samples열)
    plt.figure(figsize=(20, 5))
    
    for idx, res in enumerate(visualization_results):
        plt.subplot(1, num_samples, idx + 1)
        
        # 이미지 로드 및 리사이징
        image = Image.open(res['img_path']).convert('RGB').resize([224, 224])
        
        # 핵심 단어(인덱스 1)의 어텐션 선택 (예: 'dog', 'person' 등 주요 명사 시점)
        target_idx = min(1, len(res['words']) - 1)
        
        # 텐서 타입을 넘파이로 변환
        if isinstance(res['alphas'][target_idx], torch.Tensor):
            alp = res['alphas'][target_idx].cpu().detach().reshape(14, 14).numpy()
        else:
            alp = np.array(res['alphas'][target_idx]).reshape(14, 14)
            
        alp_img = cv2.resize(alp, (224, 224))
        
        # 이미지 오버레이 시각화
        plt.imshow(image)
        plt.imshow(alp_img, alpha=0.6, cmap='jet')
        
        # 생성된 캡션의 앞부분을 제목으로 표시
        caption_preview = ' '.join(res['words'][:4]) + "..."
        plt.title(f"Sample {idx+1}\n{caption_preview}", fontsize=10)
        plt.axis('off')

    plt.tight_layout()
    
    # 결과 저장
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    save_path = os.path.join(save_dir, "group_analysis_report.png")
    plt.savefig(save_path)
    print(f"✅ [황대겸 미션] 5장 통합 그룹 시각화가 완료되었습니다: {save_path}")
    plt.show()
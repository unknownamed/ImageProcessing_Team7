# utils.py
import nltk
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
from nltk.translate.meteor_score import meteor_score
from pycocoevalcap.cider.cider import Cider

# [위치 이동됨] METEOR 평가에 필요한 데이터 다운로드
nltk.download('wordnet', quiet=True)

def compute_metrics(ref_dict, hyp_dict):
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
"""ArcFace/LFW fixed-threshold evaluation. Run: python -m scripts.evaluate_lfw --limit 20"""
import argparse
import csv
import json
import time
from pathlib import Path
import cv2
import numpy as np
from src.config import PROJECT_ROOT, SIMILARITY_THRESHOLD
from src.face_detector import FaceDetector
from src.face_alignment import align_face
from src.face_embedder import FaceEmbedder
from src.face_matcher import FaceMatcher
from src.lfw_dataset import load_lfw_pairs


def compute_metrics(rows, threshold):
    valid = [r for r in rows if r['status'] == 'ok']
    tp = sum(r['label'] == 1 and r['predicted'] == 1 for r in valid)
    tn = sum(r['label'] == 0 and r['predicted'] == 0 for r in valid)
    fp = sum(r['label'] == 0 and r['predicted'] == 1 for r in valid)
    fn = sum(r['label'] == 1 and r['predicted'] == 0 for r in valid)
    fail = len(rows)-len(valid)
    def div(a,b): return round(a/b, 6) if b else None
    return {'model':'ArcFace','threshold':threshold,'pairs_total':len(rows),
            'pairs_scored':len(valid),'pairs_failed':fail,
            'tp':tp,'tn':tn,'fp':fp,'fn':fn,
            'accuracy_scored':div(tp+tn,len(valid)),
            'end_to_end_success_rate':div(tp+tn,len(rows)),
            'precision':div(tp,tp+fp),'recall_tpr':div(tp,tp+fn),
            'f1':div(2*tp,2*tp+fp+fn),'far_fpr':div(fp,fp+tn),
            'frr_fnr':div(fn,fn+tp)}


def run(dataset_dir, output_dir, limit=None, threshold=SIMILARITY_THRESHOLD):
    pairs=load_lfw_pairs(dataset_dir)
    if limit is not None:
        if limit < 1: raise ValueError('limit must be positive')
        pairs=pairs[:limit]
    output_dir.mkdir(parents=True,exist_ok=True)
    detector=FaceDetector()
    embedder=FaceEmbedder('ArcFace')
    matcher=FaceMatcher(threshold)
    cache={}
    embed_ms=[]
    def embedding(path):
        if path in cache: return cache[path]
        try:
            image=cv2.imread(str(path))
            if image is None: raise ValueError('unreadable_image')
            faces=[f for f in detector.detect(image) if f['confidence'] >= .90
                   and min(f['box'][2],f['box'][3]) >= 25]
            if len(faces)!=1: raise ValueError(f'valid_face_count_{len(faces)}')
            face=align_face(image,faces[0])
            t=time.perf_counter()
            vec=embedder.extract(face)
            embed_ms.append((time.perf_counter()-t)*1000)
            cache[path]=(vec,'ok')
        except (ValueError, cv2.error) as err:
            cache[path]=(None,f'error:{type(err).__name__}:{err}')
        return cache[path]
    rows=[]
    for n,pair in enumerate(pairs,1):
        a,sa=embedding(pair.image_a)
        b,sb=embedding(pair.image_b)
        status='ok' if sa=='ok' and sb=='ok' else f'{sa};{sb}'
        score=matcher.cosine_similarity(a,b) if status=='ok' else None
        pred=int(score >= threshold) if score is not None else None
        rows.append({'pair_id':pair.index,'image_a':str(pair.image_a.relative_to(dataset_dir)),
          'image_b':str(pair.image_b.relative_to(dataset_dir)), 'label':pair.label,
          'similarity':score,'predicted':pred,
          'correct':int(pred==pair.label) if pred is not None else None,'status':status})
        if n==1 or n%100==0 or n==len(pairs): print(f'Processed {n}/{len(pairs)} pairs; images={len(cache)}')
    with (output_dir/'lfw_arcface_pairs.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    summary=compute_metrics(rows,threshold)
    summary['unique_images_attempted']=len(cache)
    summary['embedding_mean_ms']=round(float(np.mean(embed_ms)),3) if embed_ms else None
    summary['embedding_p95_ms']=round(float(np.percentile(embed_ms,95)),3) if embed_ms else None
    summary['note']='Fixed 0.70 demonstration threshold; not calibrated on LFW. Processing failures excluded from accuracy_scored but counted against end_to_end_success_rate.'
    (output_dir/'lfw_arcface_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    return summary

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--dataset',type=Path,default=PROJECT_ROOT/'data'/'lfw')
    parser.add_argument('--output',type=Path,default=PROJECT_ROOT/'outputs'/'evaluation')
    parser.add_argument('--limit',type=int)
    parser.add_argument('--threshold',type=float,default=SIMILARITY_THRESHOLD)
    args=parser.parse_args()
    run(args.dataset.resolve(),args.output.resolve(),args.limit,args.threshold)

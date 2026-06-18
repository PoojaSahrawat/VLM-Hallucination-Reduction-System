import os
import json
import random
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import defaultdict
from tqdm import tqdm

from config import *
from utils import load_image, draw_bounding_boxes, extract_noun_phrases, word_to_coco_category
from pipeline import run_pipeline
from agents import LanguageGenerator

def evaluate_pipeline():
    with open(COCO_INSTANCES_VAL) as f: inst_data = json.load(f)
    with open(COCO_VAL_ANNOTATIONS) as f: cap_data = json.load(f)

    cat_map = {c["id"]: c["name"] for c in inst_data["categories"]}
    id2file = {img["id"]: img["file_name"] for img in cap_data["images"]}
    gt_objects_by_img = defaultdict(set)
    for ann in inst_data["annotations"]:
        gt_objects_by_img[ann["image_id"]].add(cat_map.get(ann["category_id"], ""))

    sample_ids = random.sample(list(gt_objects_by_img.keys()), min(10, len(gt_objects_by_img)))
    results_list = []
    total_verified = total_hallucinated = total_mentioned = 0

    for idx, img_id in enumerate(sample_ids):
        img_path = os.path.join(COCO_VAL_IMAGES, id2file.get(img_id, ""))
        if not os.path.exists(img_path): continue
        try:
            image = load_image(img_path)
            result = run_pipeline(image)
            n_ver = len(result.get("verified_objects", []))
            n_hal = len(result.get("hallucinated_objects", []))
            total_verified += n_ver; total_hallucinated += n_hal; total_mentioned += n_ver + n_hal

            results_list.append({
                "image_id": img_id, "caption": result["final_answer"],
                "verified": result.get("verified_objects", []),
                "hallucinated": result.get("hallucinated_objects", []),
                "confidence": result["confidence_score"], "cmcs": result["cmcs_score"],
                "gt_objects": list(gt_objects_by_img[img_id]),
                "detected": [d["label"] for d in result.get("detection_results", [])],
            })
            annotated = draw_bounding_boxes(
                image, result.get("detection_results", []),
                verified=result.get("verified_objects"),
                hallucinated=result.get("hallucinated_objects")
            )
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
            ax1.imshow(np.array(image)); ax1.set_title("Original", fontsize=14); ax1.axis("off")
            ax2.imshow(np.array(annotated))
            ax2.set_title(f"Detections - Verified: {n_ver}, Hallucinated: {n_hal}", fontsize=14)
            ax2.axis("off")
            plt.suptitle(f"Caption: {result['final_answer'][:100]}...", fontsize=11, y=0.02)
            plt.tight_layout()
            plt.savefig(os.path.join(OUTPUT_DIR, f"result_{img_id}.png"), dpi=100, bbox_inches="tight")
            plt.close()
        except Exception as e:
            print(f"Error on {img_id}: {e}")

    if total_mentioned > 0:
        print(f"Grounding accuracy: {total_verified / total_mentioned:.1%}")
    with open(os.path.join(OUTPUT_DIR, "evaluation_results.json"), "w") as f:
        json.dump(results_list, f, indent=2)

def compute_chair():
    with open(COCO_INSTANCES_VAL) as f: inst_data = json.load(f)
    cat_map = {c["id"]: c["name"] for c in inst_data["categories"]}
    gt_objects = defaultdict(set)
    for ann in inst_data["annotations"]:
        gt_objects[ann["image_id"]].add(cat_map.get(ann["category_id"], ""))
        
    with open(COCO_VAL_ANNOTATIONS) as f: cap_data = json.load(f)
    id2file = {img["id"]: img["file_name"] for img in cap_data["images"]}
    
    valid_ids = list(gt_objects.keys()); random.shuffle(valid_ids)
    sample_ids = valid_ids[:50]
    
    total_sentences = hallucinated_sentences = total_objects = hallucinated_objects = 0
    chair_results = []
    
    for img_id in tqdm(sample_ids, desc="CHAIR Eval"):
        img_path = os.path.join(COCO_VAL_IMAGES, id2file.get(img_id, ""))
        if not os.path.exists(img_path): continue
        try:
            image = load_image(img_path)
            result = run_pipeline(image)
            caption = result["final_answer"]
            mentioned = extract_noun_phrases(caption)
            true_objs = gt_objects[img_id]
            
            sentence_has_hallucination = False
            hal_in_sentence = 0
            for obj in mentioned:
                found = False
                obj_coco = word_to_coco_category(obj.lower())
                for to in true_objs:
                    to_coco = word_to_coco_category(to.lower())
                    if obj.lower() == to.lower() or (obj_coco and obj_coco == to_coco) or obj_coco == to.lower():
                        found = True; break
                if not found:
                    sentence_has_hallucination = True
                    hal_in_sentence += 1
                    
            total_sentences += 1; total_objects += len(mentioned)
            if sentence_has_hallucination: hallucinated_sentences += 1
            hallucinated_objects += hal_in_sentence
            chair_results.append({"image_id": img_id, "caption": caption, "hallucinations": hal_in_sentence})
        except Exception: continue
            
    chair_s = hallucinated_sentences / total_sentences if total_sentences > 0 else 0
    chair_i = hallucinated_objects / total_objects if total_objects > 0 else 0
    res = {"CHAIR_s": round(chair_s, 4), "CHAIR_i": round(chair_i, 4)}
    with open(os.path.join(OUTPUT_DIR, "chair_results.json"), "w") as f: json.dump(res, f, indent=2)

def compute_pope():
    with open(COCO_INSTANCES_VAL) as f: inst_data = json.load(f)
    cat_map = {c["id"]: c["name"] for c in inst_data["categories"]}
    img_objects = defaultdict(set); cat_freq = defaultdict(int)
    cat_cooc = defaultdict(lambda: defaultdict(int))
    for ann in inst_data["annotations"]:
        cname = cat_map.get(ann["category_id"], "")
        img_objects[ann["image_id"]].add(cname)
        cat_freq[cname] += 1
    for img_id, objs in img_objects.items():
        for o1 in objs:
            for o2 in objs:
                if o1 != o2: cat_cooc[o1][o2] += 1
                
    with open(COCO_VAL_ANNOTATIONS) as f: cap_data = json.load(f)
    id2file = {img["id"]: img["file_name"] for img in cap_data["images"]}
    
    valid = [i for i, objs in img_objects.items() if len(objs) >= 3]
    random.shuffle(valid); sample_ids = valid[:100]
    
    questions = []
    for img_id in sample_ids:
        pres = list(img_objects[img_id])
        absent = [c for c in COCO_CATEGORIES if c not in pres]
        for obj in random.sample(pres, min(3, len(pres))):
            questions.append({"img_id": img_id, "obj": obj, "ans": "yes", "strat": "all"})
        for obj in random.sample(absent, min(1, len(absent))):
            questions.append({"img_id": img_id, "obj": obj, "ans": "no", "strat": "random"})
        abs_pop = sorted(absent, key=lambda x: cat_freq.get(x, 0), reverse=True)
        for obj in abs_pop[:1]:
            questions.append({"img_id": img_id, "obj": obj, "ans": "no", "strat": "popular"})
        co_scores = {a: sum(cat_cooc[p].get(a, 0) for p in pres) for a in absent}
        abs_adv = sorted(absent, key=lambda x: co_scores.get(x, 0), reverse=True)
        for obj in abs_adv[:1]:
            questions.append({"img_id": img_id, "obj": obj, "ans": "no", "strat": "adversarial"})
            
    results_by_strat = {s: {"tp":0, "fp":0, "tn":0, "fn":0} for s in ["random", "popular", "adversarial"]}
    lg = LanguageGenerator(use_qlora=True)
    img_cache = {}
    for q in tqdm(questions, desc="POPE Eval"):
        if q["img_id"] not in img_cache:
            path = os.path.join(COCO_VAL_IMAGES, id2file.get(q["img_id"], ""))
            try: img_cache[q["img_id"]] = load_image(path)
            except: continue
        img = img_cache.get(q["img_id"])
        if not img: continue
        prompt = f"Question: Is there a {q['obj']} in the image? Answer:"
        ans_raw = lg.run(img, prompt)["draft_response"].lower()
        pred_yes = "yes" in ans_raw or ans_raw.startswith("y")
        gt_yes = q["ans"] == "yes"
        strats = [q["strat"]] if q["strat"] != "all" else ["random", "popular", "adversarial"]
        for s in strats:
            if gt_yes and pred_yes: results_by_strat[s]["tp"] += 1
            elif not gt_yes and pred_yes: results_by_strat[s]["fp"] += 1
            elif not gt_yes and not pred_yes: results_by_strat[s]["tn"] += 1
            else: results_by_strat[s]["fn"] += 1

    final_pope = {}
    for s, counts in results_by_strat.items():
        tp, fp, tn, fn = counts["tp"], counts["fp"], counts["tn"], counts["fn"]
        total = tp + fp + tn + fn
        acc = (tp + tn) / total if total > 0 else 0
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
        final_pope[s] = {"Accuracy": round(acc, 4), "F1": round(f1, 4)}
    with open(os.path.join(OUTPUT_DIR, "pope_results.json"), "w") as f: json.dump(final_pope, f, indent=2)

if __name__ == "__main__":
    evaluate_pipeline()
    compute_chair()
    compute_pope()

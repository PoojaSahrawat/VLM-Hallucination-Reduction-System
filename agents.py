import os
import torch
import torch.nn as nn
import json
import re
import hashlib
from transformers import CLIPModel, CLIPProcessor
from config import *
from utils import *

class VisionEncoder:
    def __init__(self, model=None, processor=None):
        if model and processor:
            self.model, self.processor = model, processor
        else:
            self.processor = CLIPProcessor.from_pretrained(CLIP_MODEL_NAME)
            self.model     = CLIPModel.from_pretrained(CLIP_MODEL_NAME).to(DEVICE)
            self.model.eval()
        self._cache = {}

    @torch.no_grad()
    def run(self, image):
        h = hashlib.md5(image.resize((32, 32)).tobytes()).hexdigest()
        if h in self._cache:
            return self._cache[h]
        inputs = self.processor(images=image, return_tensors="pt").to(DEVICE)
        feat   = self.model.get_image_features(**inputs)
        if not isinstance(feat, torch.Tensor):
            feat = feat.pooler_output
        feat = feat / (feat.norm(p=2, dim=-1, keepdim=True) + 1e-8)
        result = {"image_features": feat, "image_size": image.size, "raw_image": image}
        self._cache[h] = result
        return result

    @torch.no_grad()
    def encode_text(self, texts):
        inputs = self.processor(text=texts, return_tensors="pt", padding=True, truncation=True).to(DEVICE)
        feat = self.model.get_text_features(**inputs)
        if not isinstance(feat, torch.Tensor):
            feat = feat.pooler_output
        return feat / (feat.norm(p=2, dim=-1, keepdim=True) + 1e-8)

class LanguageGenerator:
    def __init__(self, use_qlora=False):
        from transformers import Blip2Processor, Blip2ForConditionalGeneration
        self.processor = Blip2Processor.from_pretrained(BLIP2_MODEL_NAME)
        self.model = Blip2ForConditionalGeneration.from_pretrained(
            BLIP2_MODEL_NAME, torch_dtype=TORCH_DTYPE
        ).to(DEVICE)
        self.model.eval()
        self.detected_labels = []

    def set_detections(self, labels):
        self.detected_labels = labels or []

    @torch.no_grad()
    def run(self, image, query="Describe this image.", constrained_prompt=None, hallucinated_objects=None):
        device = next(self.model.parameters()).device

        if constrained_prompt is not None:
            prompt = constrained_prompt
        elif self.detected_labels:
            prompt = build_detection_guided_prompt(self.detected_labels)
        else:
            ql = query.lower().strip()
            if ql.startswith("is there") or ql.startswith("are there") or "?" in query:
                prompt = f"Question: {query} Answer:"
            else:
                prompt = "Question: What is happening in this image? Answer:"

        inputs = self.processor(
            images=image, text=prompt, return_tensors="pt",
            truncation=True, max_length=64,
        ).to(device)

        outputs = self.model.generate(
            **inputs, max_new_tokens=80, num_beams=4,
            repetition_penalty=1.3, early_stopping=True,
        )

        caption = self.processor.decode(outputs[0], skip_special_tokens=True).strip()

        for prefix in [prompt.strip(), "Question:", "Answer:", "caption:"]:
            if caption.lower().startswith(prefix.lower()):
                caption = caption[len(prefix):].strip()

        if hallucinated_objects:
            for obj in hallucinated_objects:
                caption = re.sub(
                    r'\b(?:a|an|the)\s+' + re.escape(obj.lower()) + r'\b',
                    '', caption, flags=re.IGNORECASE)
                caption = re.sub(
                    r'\b' + re.escape(obj.lower()) + r'\b',
                    '', caption, flags=re.IGNORECASE)
            caption = re.sub(r'\s+', ' ', caption).strip().strip(',').strip()

        if len(caption) < 5:
            caption = "A scene with various objects."

        return {
            "draft_response": caption,
            "token_scores": [],
            "token_ids": outputs[0].cpu().tolist(),
            "query_used": prompt,
        }

class HallucinationClassifier(nn.Module):
    def __init__(self, input_dim=1024, hidden_dim=512):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(hidden_dim // 2, 1), nn.Sigmoid()
        )
    def forward(self, img_f, txt_f):
        return self.network(torch.cat([img_f, txt_f], dim=-1))

class ConfidenceAgent:
    def __init__(self, vision_encoder=None):
        self.vision_encoder = vision_encoder
        self.classifier     = None
        path = os.path.join(MODEL_SAVE_DIR, "hallucination_classifier.pth")
        if os.path.exists(path):
            self.classifier = HallucinationClassifier().to(DEVICE)
            self.classifier.load_state_dict(torch.load(path, map_location=DEVICE))
            self.classifier.eval()

    def run(self, token_scores, draft_response, image_features=None,
            threshold=None, verified=None, hallucinated=None):
        th = threshold or CONFIDENCE_THRESHOLD
        conf_map = [{"index": i, "confidence": s} for i, s in enumerate(token_scores)] if token_scores else []
        low = [e for e in conf_map if e["confidence"] < th]
        overall = sum(token_scores) / len(token_scores) if token_scores else 0.5
        low_ratio = len(low) / len(token_scores) if token_scores else 0

        verified = verified or []
        hallucinated = hallucinated or []
        total_objs = len(verified) + len(hallucinated)
        grounding_score = len(verified) / total_objs if total_objs > 0 else 0.5

        hal_prob = None
        if self.classifier is not None and image_features is not None and self.vision_encoder:
            with torch.no_grad():
                tf = self.vision_encoder.encode_text([draft_response])
                img_f_in = image_features.view(1, 512).to(DEVICE)
                txt_f_in = tf.view(1, 512).to(DEVICE)
                hal_prob = self.classifier(img_f_in, txt_f_in).item()

        if hal_prob is not None:
            combined = 0.3 * overall + 0.4 * (1 - hal_prob) + 0.3 * grounding_score
        else:
            combined = 0.6 * grounding_score + 0.4 * overall

        needs_regen = (
            low_ratio > CONFIDENCE_LOW_RATIO_LIMIT
            or (hal_prob is not None and hal_prob > 0.5)
            or grounding_score < 0.4
        )
        return {
            "confidence_score": round(float(combined), 4),
            "confidence_map": conf_map,
            "low_confidence_tokens": low,
            "hallucination_probability": hal_prob,
            "needs_regeneration": needs_regen,
        }

class RetrievalAgent:
    def __init__(self, vision_encoder=None):
        self.vision_encoder = vision_encoder
        self.kb, self.kb_emb = [], None
        if os.path.exists(COCO_VAL_ANNOTATIONS):
            with open(COCO_VAL_ANNOTATIONS) as f:
                captions = [a["caption"] for a in json.load(f).get("annotations", [])]
            step = max(1, len(captions) // 5000)
            self.kb = captions[::step][:5000]
        else:
            self.kb = ["A person sitting in a room", "A dog playing in a park",
                       "A car on a street", "Food on a table", "A cat on a couch"]

    def _encode_kb(self):
        if self.kb_emb is not None or not self.vision_encoder:
            return
        all_e = []
        for i in range(0, len(self.kb), 128):
            all_e.append(self.vision_encoder.encode_text(self.kb[i:i + 128]).cpu())
        self.kb_emb = torch.cat(all_e, dim=0)

    @torch.no_grad()
    def run(self, image_features, top_k=None):
        k = top_k or RETRIEVAL_TOP_K
        self._encode_kb()
        if self.kb_emb is None:
            return {"retrieved_evidence": [], "similarity_scores": [], "contextual_hints": ""}
        img_f = image_features.view(1, 512).cpu().float()
        sims  = torch.mm(img_f, self.kb_emb.float().T).squeeze(0)
        vals, idxs = sims.topk(min(k, len(self.kb)))
        evidence = [self.kb[i] for i in idxs.tolist()]
        scores   = [round(v, 4) for v in vals.tolist()]
        return {
            "retrieved_evidence": evidence,
            "similarity_scores":  scores,
            "contextual_hints":   " | ".join(evidence[:3]),
        }

class GroundingAgent:
    def __init__(self, vision_encoder=None):
        from transformers import DetrImageProcessor, DetrForObjectDetection
        self.processor      = DetrImageProcessor.from_pretrained(DETR_MODEL_NAME)
        self.model          = DetrForObjectDetection.from_pretrained(DETR_MODEL_NAME).to(DEVICE)
        self.model.eval()
        self.vision_encoder = vision_encoder

    @torch.no_grad()
    def _detect(self, image, th=0.7):
        inputs  = self.processor(images=image, return_tensors="pt").to(DEVICE)
        outputs = self.model(**inputs)
        target  = torch.tensor([image.size[::-1]]).to(DEVICE)
        results = self.processor.post_process_object_detection(
            outputs, target_sizes=target, threshold=th
        )[0]
        return [
            {"label": self.model.config.id2label.get(int(l), "obj"),
             "confidence": round(float(s), 4),
             "box": [round(float(c), 1) for c in b]}
            for s, l, b in zip(results["scores"], results["labels"], results["boxes"])
        ]

    def detect_only(self, image, th=0.7):
        dets = self._detect(image, th)
        return list(set(d["label"] for d in dets))

    def _synonym_match(self, obj, detected_labels):
        obj_lower = obj.lower().strip()
        for label in detected_labels:
            ll = label.lower()
            if obj_lower == ll or obj_lower in ll or ll in obj_lower:
                return True, label, "exact"

        obj_coco = word_to_coco_category(obj_lower)
        if obj_coco:
            for label in detected_labels:
                label_coco = word_to_coco_category(label.lower())
                if label_coco and label_coco == obj_coco:
                    return True, label, "synonym"
                if label.lower() == obj_coco.lower():
                    return True, label, "synonym"

        for label in detected_labels:
            label_coco = word_to_coco_category(label.lower())
            if label_coco:
                syns = COCO_SYNONYMS.get(label_coco, [])
                if obj_lower in [s.lower() for s in syns]:
                    return True, label, "synonym"

        if self.vision_encoder and detected_labels:
            try:
                of = self.vision_encoder.encode_text([f"a {obj}"])
                lf = self.vision_encoder.encode_text([f"a {l}" for l in detected_labels])
                sims = torch.mm(of, lf.T).squeeze(0)
                best = sims.argmax().item()
                if sims[best].item() >= GROUNDING_SIMILARITY_THRESHOLD:
                    return True, detected_labels[best], f"clip({sims[best].item():.3f})"
            except Exception:
                pass

        return False, None, "none"

    def run(self, image, draft_response, detection_threshold=0.7):
        dets = self._detect(image, detection_threshold)
        det_labels = list(set(d["label"] for d in dets))

        mentioned = extract_noun_phrases(draft_response)

        verified, hallucinated, match_details = [], [], []
        for obj in mentioned:
            is_matched, best_match, method = self._synonym_match(obj, det_labels)
            if is_matched:
                verified.append(obj)
                match_details.append({"mentioned": obj, "matched_to": best_match,
                                      "method": method, "status": "verified"})
            else:
                hallucinated.append(obj)
                match_details.append({"mentioned": obj, "matched_to": None,
                                      "method": "none", "status": "hallucinated"})

        grounded = draft_response
        return {
            "verified_objects": verified,
            "hallucinated_objects": hallucinated,
            "grounded_response": grounded,
            "detection_results": dets,
            "all_detected_labels": det_labels,
            "match_details": match_details,
        }

class CMCSHead(nn.Module):
    def __init__(self, input_dim=1024, hidden_dim=512):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(hidden_dim // 2, 1), nn.Sigmoid()
        )
    def forward(self, img_f, txt_f):
        return self.network(torch.cat([img_f, txt_f], dim=-1))

class ConsistencyAgent:
    def __init__(self, vision_encoder=None):
        self.vision_encoder = vision_encoder
        self.cmcs_head      = None
        path = os.path.join(MODEL_SAVE_DIR, "cmcs_head.pth")
        if os.path.exists(path):
            self.cmcs_head = CMCSHead().to(DEVICE)
            self.cmcs_head.load_state_dict(torch.load(path, map_location=DEVICE))
            self.cmcs_head.eval()

    @torch.no_grad()
    def run(self, image_features, response_text, raw_image=None, threshold_override=None):
        if not self.vision_encoder:
            return {"cmcs_score": 0.5, "cosine_similarity": 0.5,
                    "learned_score": None, "passes_threshold": True,
                    "threshold_used": CMCS_THRESHOLD}
        tf = self.vision_encoder.encode_text([response_text])
        img_f = image_features.view(1, 512).float()
        txt_f = tf.view(1, 512).float()
        cos = torch.nn.functional.cosine_similarity(img_f, txt_f, dim=-1).item()
        learned = None
        if self.cmcs_head is not None:
            learned = self.cmcs_head(img_f.to(DEVICE), txt_f.to(DEVICE)).item()
        score = 0.3 * cos + 0.7 * learned if learned is not None else cos
        base_th = threshold_override or CMCS_THRESHOLD
        adj_th = base_th * (1 - 0.15 * compute_image_complexity(raw_image)) if raw_image else base_th
        return {
            "cmcs_score": round(score, 4),
            "cosine_similarity": round(cos, 4),
            "learned_score": round(learned, 4) if learned is not None else None,
            "passes_threshold": score >= adj_th,
            "threshold_used": round(adj_th, 4),
        }

class FinalResponseAgent:
    def run(self, lang, conf, retr, ground, consist, iterations=0, history=None):
        draft = lang.get("draft_response", "")
        grounded = ground.get("grounded_response", draft)
        answer = grounded if grounded and len(grounded.strip()) >= 5 else draft
        hal_flag = len(ground.get("hallucinated_objects", [])) > 2
        trace = (
            f"Confidence: {conf.get('confidence_score', 0):.4f} | "
            f"CMCS: {consist.get('cmcs_score', 0):.4f}\n"
            f"Verified: {ground.get('verified_objects', [])} | "
            f"Hallucinated: {ground.get('hallucinated_objects', [])}\n"
            f"Iterations: {iterations} | "
            f"Retrieval top: {retr.get('similarity_scores', [0])[0] if retr.get('similarity_scores') else 0:.4f}"
        )
        return {
            "final_answer": answer,
            "confidence_score": round(conf.get("confidence_score", 0), 4),
            "cmcs_score": round(consist.get("cmcs_score", 0), 4),
            "verified_objects": ground.get("verified_objects", []),
            "hallucination_flag": hal_flag,
            "explanation": trace,
            "detection_results": ground.get("detection_results", []),
            "hallucinated_objects": ground.get("hallucinated_objects", []),
            "iterations_used": iterations,
        }

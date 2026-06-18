import re
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from io import BytesIO
import requests
from config import word_to_coco_category, is_coco_matchable

def load_image(path_or_url):
    if path_or_url.startswith(("http://", "https://")):
        r = requests.get(path_or_url, timeout=15)
        r.raise_for_status()
        image = Image.open(BytesIO(r.content))
    else:
        image = Image.open(path_or_url)
    return image.convert("RGB")

def compute_image_complexity(image):
    img = np.array(image.resize((224, 224)))
    gray = np.mean(img, axis=2)
    edge = (np.mean(np.abs(np.diff(gray, axis=1))) +
            np.mean(np.abs(np.diff(gray, axis=0)))) / 2
    color_var = np.mean(np.var(img.reshape(-1, 3), axis=0))
    return float(np.clip(0.6 * min(edge / 50, 1) + 0.4 * min(color_var / 3000, 1), 0, 1))

def draw_bounding_boxes(image, detections, verified=None, hallucinated=None):
    ann  = image.copy()
    draw = ImageDraw.Draw(ann)
    verified_set = set(v.lower() for v in (verified or []))
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None
    for det in detections:
        label = det.get("label", "")
        box   = det.get("box", [0, 0, 0, 0])
        conf  = det.get("confidence", 0)
        label_coco = word_to_coco_category(label.lower())
        is_verified = label.lower() in verified_set
        if not is_verified and label_coco:
            for v in verified_set:
                v_coco = word_to_coco_category(v)
                if v_coco and v_coco == label_coco:
                    is_verified = True
                    break
        color = "#00E676" if is_verified else "#448AFF"
        draw.rectangle(box, outline=color, width=3)
        draw.text((box[0], box[1] - 15), f"{label} ({conf:.2f})", fill=color, font=font)
    return ann

try:
    import spacy
    _nlp = spacy.load("en_core_web_sm")
    _SPACY_AVAILABLE = True
except Exception:
    _SPACY_AVAILABLE = False

_NP_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been",
    "have", "has", "had", "do", "does", "did", "will", "would",
    "could", "should", "may", "might", "can", "to", "of", "in",
    "for", "on", "with", "at", "by", "from", "as", "into", "through",
    "and", "or", "but", "not", "this", "that", "these", "those",
    "it", "its", "they", "them", "their", "we", "us", "our",
    "you", "your", "he", "him", "his", "she", "her", "i", "my", "me",
    "what", "which", "who", "image", "photo", "picture", "scene",
    "appears", "seems", "looks", "shows", "visible", "seen",
    "sitting", "standing", "holding", "wearing", "next", "near",
    "front", "behind", "large", "small", "big",
    "question", "answer", "context", "detail", "reference", "describe",
    "description", "object", "objects", "thing", "things", "way", "lot",
    "kind", "type", "use", "part", "side", "area", "place",
    "confirmed", "precise", "clearly", "very", "only",
    "just", "also", "well", "here", "there",
    "room", "living", "kitchen", "bedroom", "bathroom", "street",
    "road", "park", "field", "city", "building", "wall", "floor",
    "ceiling", "sky", "water", "ground", "grass", "tree", "trees",
    "day", "night", "time", "group", "pair", "bunch", "number",
    "view", "background", "foreground", "middle", "center",
}

def extract_noun_phrases(text):
    if _SPACY_AVAILABLE:
        doc = _nlp(text)
        raw_nouns = []
        for chunk in doc.noun_chunks:
            root = chunk.root.text.lower().strip()
            if root in _NP_STOPWORDS or len(root) <= 2 or not root.isalpha():
                continue
            clean = chunk.text.lower().strip()
            for article in ["a ", "an ", "the ", "some ", "many ", "several "]:
                if clean.startswith(article):
                    clean = clean[len(article):]
            if len(clean) > 1:
                raw_nouns.append(clean)
    else:
        words = re.findall(r'\b\w+\b', text.lower())
        raw_nouns = list(set(
            w for w in words
            if w not in _NP_STOPWORDS and len(w) > 2 and w.isalpha()
        ))

    coco_nouns = []
    for noun in raw_nouns:
        if is_coco_matchable(noun):
            coco_nouns.append(noun)
        else:
            for word in noun.split():
                if is_coco_matchable(word):
                    coco_nouns.append(word)
                    break
    return list(set(coco_nouns))

def remove_objects_from_text(text, objects_to_remove):
    c = text
    for obj in objects_to_remove:
        c = re.sub(rf'\b(?:a|an|the)\s+{re.escape(obj)}\b', '', c, flags=re.IGNORECASE)
        c = re.sub(rf'\b{re.escape(obj)}\b', '', c, flags=re.IGNORECASE)
    c = re.sub(r'\s+', ' ', c).strip()
    return c if len(c) > 5 else "The image content could not be reliably described."

def build_detection_guided_prompt(detected_labels):
    if not detected_labels:
        return "Question: What is happening in this image? Answer:"
    unique = list(dict.fromkeys(detected_labels))[:6]
    if len(unique) == 1:
        obj_str = unique[0]
    elif len(unique) == 2:
        obj_str = f"{unique[0]} and {unique[1]}"
    else:
        obj_str = ", ".join(unique[:-1]) + f", and {unique[-1]}"
    return f"Question: Describe this image containing {obj_str}. Answer:"

def build_constrained_prompt(query, ctx="", verified=None, hallucinated=None, iteration=0):
    if verified and len(verified) > 0:
        clean = [o for o in verified[:5] if len(o) > 2]
        if clean:
            focus = ", ".join(clean)
            return f"Question: Describe this image showing {focus}. Answer:"
    return "Question: What is happening in this image? Answer:"

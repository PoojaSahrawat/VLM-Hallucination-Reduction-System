import os
import json
import random
import gc
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor, Blip2Processor, Blip2ForConditionalGeneration, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, TaskType
from collections import defaultdict

from config import *
from utils import load_image
from agents import HallucinationClassifier, CMCSHead

def generate_training_data(split, num_samples):
    cap_file  = COCO_TRAIN_ANNOTATIONS if split == "train" else COCO_VAL_ANNOTATIONS
    inst_file = COCO_INSTANCES_TRAIN   if split == "train" else COCO_INSTANCES_VAL
    img_dir   = COCO_TRAIN_IMAGES      if split == "train" else COCO_VAL_IMAGES

    with open(cap_file)  as f: cap_data  = json.load(f)
    with open(inst_file) as f: inst_data = json.load(f)

    id2file         = {img["id"]: img["file_name"] for img in cap_data["images"]}
    captions_by_img = defaultdict(list)
    for ann in cap_data["annotations"]:
        captions_by_img[ann["image_id"]].append(ann["caption"])

    cat_map        = {c["id"]: c["name"] for c in inst_data["categories"]}
    objects_by_img = defaultdict(set)
    for ann in inst_data["annotations"]:
        objects_by_img[ann["image_id"]].add(cat_map.get(ann["category_id"], ""))

    valid_ids = list(set(captions_by_img.keys()) & set(objects_by_img.keys()))
    random.shuffle(valid_ids)

    pairs = []
    for _ in range(num_samples):
        img_id  = random.choice(valid_ids)
        caption = random.choice(captions_by_img[img_id])
        objects = objects_by_img[img_id]
        path    = os.path.join(img_dir, id2file.get(img_id, ""))

        if random.random() < HALLUCINATION_INJECTION_RATE:
            absent = [o for o in COCO_CATEGORIES if o not in objects]
            if absent:
                fake = random.choice(absent)
                caption = caption.rstrip(".") + f" with a {fake} nearby."
            pairs.append({"image_path": path, "image_id": img_id, "caption": caption,
                           "label": 1, "ground_truth_objects": list(objects),
                           "original_caption": caption})
        else:
            pairs.append({"image_path": path, "image_id": img_id, "caption": caption,
                           "label": 0, "ground_truth_objects": list(objects),
                           "original_caption": caption})
    return pairs

class FeatureDataset(Dataset):
    def __init__(self, pairs, clip_model, clip_processor):
        self.pairs = pairs
        self.clip_model = clip_model
        self.clip_processor = clip_processor
    def __len__(self): return len(self.pairs)
    @torch.no_grad()
    def __getitem__(self, idx):
        p = self.pairs[idx]
        try: img = Image.open(p["image_path"]).convert("RGB")
        except Exception: return torch.zeros(512), torch.zeros(512), torch.tensor(float(p["label"]))
        try:
            img_in = self.clip_processor(images=img, return_tensors="pt").to(DEVICE)
            img_out = self.clip_model.get_image_features(**img_in)
            if not isinstance(img_out, torch.Tensor): img_out = img_out.pooler_output
            img_f = img_out.view(512)
            img_f = img_f / (img_f.norm(p=2) + 1e-8)
            img_f = img_f.cpu()
            txt_in = self.clip_processor(text=[p["caption"]], return_tensors="pt", padding=True, truncation=True).to(DEVICE)
            txt_out = self.clip_model.get_text_features(**txt_in)
            if not isinstance(txt_out, torch.Tensor): txt_out = txt_out.pooler_output
            txt_f = txt_out.view(512)
            txt_f = txt_f / (txt_f.norm(p=2) + 1e-8)
            txt_f = txt_f.cpu()
        except Exception as e:
            return torch.zeros(512), torch.zeros(512), torch.tensor(float(p["label"]))
        return img_f, txt_f, torch.tensor(float(p["label"]))

class CMCSDataset(Dataset):
    def __init__(self, pairs, clip_model, clip_processor):
        self.pairs, self.cm, self.cp = pairs, clip_model, clip_processor
    def __len__(self): return len(self.pairs)
    @torch.no_grad()
    def __getitem__(self, idx):
        p = self.pairs[idx]
        try: img = Image.open(p["image_path"]).convert("RGB")
        except Exception: return torch.zeros(512), torch.zeros(512), torch.tensor(0.0)
        try:
            img_in = self.cp(images=img, return_tensors="pt").to(DEVICE)
            img_out = self.cm.get_image_features(**img_in)
            if not isinstance(img_out, torch.Tensor): img_out = img_out.pooler_output
            img_f = img_out.view(512); img_f = img_f / (img_f.norm(p=2) + 1e-8); img_f = img_f.cpu()
            txt_in = self.cp(text=[p["caption"]], return_tensors="pt", padding=True, truncation=True).to(DEVICE)
            txt_out = self.cm.get_text_features(**txt_in)
            if not isinstance(txt_out, torch.Tensor): txt_out = txt_out.pooler_output
            txt_f = txt_out.view(512); txt_f = txt_f / (txt_f.norm(p=2) + 1e-8); txt_f = txt_f.cpu()
        except Exception:
            return torch.zeros(512), torch.zeros(512), torch.tensor(0.0)
        if p["label"] == 0:
            cos = torch.nn.functional.cosine_similarity(img_f.unsqueeze(0), txt_f.unsqueeze(0)).item()
            target = max(0.5, min(1.0, 0.5 + cos))
        else:
            target = 0.1
        return img_f, txt_f, torch.tensor(target)

def train_all():
    print("Generating hallucination training pairs from COCO...")
    train_pairs = generate_training_data("train", NUM_TRAINING_SAMPLES)
    val_pairs   = generate_training_data("val",   NUM_VALIDATION_SAMPLES)

    with open(os.path.join(OUTPUT_DIR, "train_pairs.json"), "w") as f: json.dump(train_pairs, f)
    with open(os.path.join(OUTPUT_DIR, "val_pairs.json"),   "w") as f: json.dump(val_pairs, f)

    clip_model = CLIPModel.from_pretrained(CLIP_MODEL_NAME).to(DEVICE)
    clip_processor = CLIPProcessor.from_pretrained(CLIP_MODEL_NAME)
    clip_model.eval()

    # TRAIN CLASSIFIER
    print("Training Hallucination Classifier...")
    train_dl = DataLoader(FeatureDataset(train_pairs, clip_model, clip_processor), batch_size=64, shuffle=True)
    val_dl   = DataLoader(FeatureDataset(val_pairs,   clip_model, clip_processor), batch_size=64, shuffle=False)

    classifier = HallucinationClassifier(input_dim=1024).to(DEVICE)
    criterion = nn.BCELoss()
    optimizer = optim.AdamW(classifier.parameters(), lr=1e-3, weight_decay=0.01)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=15)
    best_val_acc, best_state = 0, None

    for epoch in range(15):
        classifier.train()
        for img_f, txt_f, labels in tqdm(train_dl, desc=f"Classifier Epoch {epoch+1}/15"):
            img_f, txt_f, labels = img_f.to(DEVICE), txt_f.to(DEVICE), labels.to(DEVICE).unsqueeze(1)
            optimizer.zero_grad()
            loss = criterion(classifier(img_f, txt_f), labels)
            loss.backward(); optimizer.step()
        scheduler.step()
        
        classifier.eval()
        vc = vt = 0
        with torch.no_grad():
            for img_f, txt_f, labels in val_dl:
                img_f, txt_f, labels = img_f.to(DEVICE), txt_f.to(DEVICE), labels.to(DEVICE).unsqueeze(1)
                preds = classifier(img_f, txt_f)
                vc += ((preds > 0.5).float() == labels).sum().item(); vt += labels.size(0)
        val_acc = vc / vt if vt else 0
        if val_acc > best_val_acc: best_val_acc, best_state = val_acc, classifier.state_dict()
    torch.save(best_state, os.path.join(MODEL_SAVE_DIR, "hallucination_classifier.pth"))

    # TRAIN CMCS
    print("Training CMCS Consistency Head...")
    cmcs_train_dl = DataLoader(CMCSDataset(train_pairs, clip_model, clip_processor), batch_size=64, shuffle=True)
    cmcs_val_dl   = DataLoader(CMCSDataset(val_pairs, clip_model, clip_processor), batch_size=64, shuffle=False)

    cmcs_head = CMCSHead(input_dim=1024).to(DEVICE)
    cmcs_criterion = nn.MSELoss()
    cmcs_optimizer = optim.AdamW(cmcs_head.parameters(), lr=1e-3, weight_decay=0.01)
    cmcs_scheduler = optim.lr_scheduler.CosineAnnealingLR(cmcs_optimizer, T_max=15)
    best_val_loss, best_cmcs_state = float("inf"), None

    for epoch in range(15):
        cmcs_head.train()
        for img_f, txt_f, targets in tqdm(cmcs_train_dl, desc=f"CMCS Epoch {epoch+1}/15"):
            img_f, txt_f, targets = img_f.to(DEVICE), txt_f.to(DEVICE), targets.to(DEVICE).unsqueeze(1)
            cmcs_optimizer.zero_grad()
            loss = cmcs_criterion(cmcs_head(img_f, txt_f), targets)
            loss.backward(); cmcs_optimizer.step()
        cmcs_scheduler.step()
        
        cmcs_head.eval()
        vloss = vn = 0
        with torch.no_grad():
            for img_f, txt_f, targets in cmcs_val_dl:
                img_f, txt_f, targets = img_f.to(DEVICE), txt_f.to(DEVICE), targets.to(DEVICE).unsqueeze(1)
                vloss += cmcs_criterion(cmcs_head(img_f, txt_f), targets).item() * targets.size(0)
                vn += targets.size(0)
        vl = vloss / vn if vn else 0
        if vl < best_val_loss: best_val_loss, best_cmcs_state = vl, cmcs_head.state_dict().copy()
    torch.save(best_cmcs_state, os.path.join(MODEL_SAVE_DIR, "cmcs_head.pth"))

    del clip_model, clip_processor; gc.collect(); torch.cuda.empty_cache()

    # QLoRA Fine-tuning
    print("QLoRA Fine-tuning BLIP-2...")
    blip_processor = Blip2Processor.from_pretrained(BLIP2_MODEL_NAME)
    qconfig = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=TORCH_DTYPE,
                                 bnb_4bit_use_double_quant=True, bnb_4bit_quant_type="nf4")
    blip_model = Blip2ForConditionalGeneration.from_pretrained(
        BLIP2_MODEL_NAME, quantization_config=qconfig, device_map="auto", torch_dtype=TORCH_DTYPE)
    blip_model = prepare_model_for_kbit_training(blip_model)

    lora_config = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.1, bias="none",
                             task_type=TaskType.CAUSAL_LM,
                             target_modules=["q_proj", "v_proj", "k_proj", "o_proj"])
    blip_model = get_peft_model(blip_model, lora_config)

    grounded = [p for p in train_pairs if p["label"] == 0]
    EPOCHS = 3; BATCH_SIZE = 4; ACCUM = 4
    MAX_STEPS = min(2000, len(grounded)) // BATCH_SIZE
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, blip_model.parameters()), lr=2e-4, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS * MAX_STEPS // ACCUM)

    blip_model.train()
    for epoch in range(EPOCHS):
        random.shuffle(grounded); accum_step = 0
        optimizer.zero_grad()
        for i in tqdm(range(0, min(2000, len(grounded)), BATCH_SIZE), desc=f"QLoRA Epoch {epoch+1}/{EPOCHS}"):
            batch = grounded[i:i+BATCH_SIZE]
            images, captions = [], []
            for b in batch:
                try: images.append(Image.open(b["image_path"]).convert("RGB")); captions.append(b["caption"])
                except Exception: continue
            if not images: continue
            try:
                target_device = next(blip_model.parameters()).device
                inputs = blip_processor(images=images, text=captions, return_tensors="pt",
                                       padding=True, truncation=True, max_length=256).to(target_device)
                if "input_ids" in inputs: inputs["labels"] = inputs["input_ids"].clone()
                outputs = blip_model(**inputs); loss = outputs.loss
                if loss is None: continue
                (loss / ACCUM).backward(); accum_step += 1
                if accum_step % ACCUM == 0:
                    torch.nn.utils.clip_grad_norm_(filter(lambda p: p.requires_grad, blip_model.parameters()), 1.0)
                    optimizer.step(); scheduler.step(); optimizer.zero_grad()
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    torch.cuda.empty_cache(); optimizer.zero_grad(); accum_step = 0; continue
                raise
        if accum_step % ACCUM != 0:
            torch.nn.utils.clip_grad_norm_(filter(lambda p: p.requires_grad, blip_model.parameters()), 1.0)
            optimizer.step(); scheduler.step(); optimizer.zero_grad()
    
    save_path = os.path.join(MODEL_SAVE_DIR, "blip2_qlora_adapter")
    blip_model.save_pretrained(save_path); blip_processor.save_pretrained(save_path)
    print(f"QLoRA adapters saved to: {save_path}")

if __name__ == "__main__":
    train_all()

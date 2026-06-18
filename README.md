# Multi-Agent VLM Hallucination Reduction System

This project contains a 7-Agent pipeline for reducing hallucinations in Vision-Language Models (VLMs).

## Architecture

- **Agent 1:** Vision Encoder (CLIP)
- **Agent 2:** Language Generator (BLIP-2 with QLoRA, Detection-Guided)
- **Agent 3:** Confidence Agent (Hallucination Classifier)
- **Agent 4:** Retrieval Agent (Captions Knowledge Base)
- **Agent 5:** Grounding Agent (DETR with Synonym-aware matching)
- **Agent 6:** Consistency Agent (CMCS Head)
- **Agent 7:** Final Response Agent

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   python -m spacy download en_core_web_sm
   ```

2. Download COCO 2017 Dataset. Update `config.py` with your dataset paths.

## Usage

- **Training:** Run `python train.py` to train the hallucination classifier, CMCS head, and QLoRA adapter for BLIP-2.
- **Inference/Pipeline:** Use `pipeline.py` to test the 7-agent pipeline on a single image.
- **Evaluation:** Run `python evaluate.py` to run evaluation (CHAIR, POPE) on the COCO validation set.
- **Dashboard:** Run `python dashboard.py` to generate an evaluation summary chart.

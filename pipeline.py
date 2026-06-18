import time
from agents import *
from config import *
from utils import *

def run_pipeline(image, query="Describe this image in detail."):
    print("🚀 Initializing 7-Agent Pipeline...")
    vision_encoder       = VisionEncoder()
    language_generator   = LanguageGenerator(use_qlora=True)
    confidence_agent     = ConfidenceAgent(vision_encoder=vision_encoder)
    retrieval_agent      = RetrievalAgent(vision_encoder=vision_encoder)
    grounding_agent      = GroundingAgent(vision_encoder=vision_encoder)
    consistency_agent    = ConsistencyAgent(vision_encoder=vision_encoder)
    final_response_agent = FinalResponseAgent()

    t0 = time.time()
    history = []

    # Step 1: Vision features
    vis = vision_encoder.run(image)

    # Step 2: DETR detection FIRST
    detected_labels = grounding_agent.detect_only(image)
    print(f"🔎 DETR detected: {detected_labels}")

    # Step 3: Detection-guided caption
    language_generator.set_detections(detected_labels)
    lang = language_generator.run(image, query)
    draft_response = lang.get("draft_response", "")
    token_scores = lang.get("token_scores", [])

    # Step 4: Full grounding verification
    gnd = grounding_agent.run(image, draft_response)

    # Step 5: Confidence
    conf = confidence_agent.run(
        token_scores, draft_response, vis["image_features"],
        verified=gnd.get("verified_objects", []),
        hallucinated=gnd.get("hallucinated_objects", []),
    )

    # Step 6: Retrieval
    retr = retrieval_agent.run(vis["image_features"])

    # Step 7: Consistency
    resp = gnd.get("grounded_response", draft_response)
    if not resp or len(resp.strip()) < 5: resp = draft_response
    cons = consistency_agent.run(vis["image_features"], resp, image)

    # Correction loop
    for i in range(MAX_CORRECTION_ITERATIONS):
        needs_fix = (
            conf.get("needs_regeneration", False)
            or len(gnd.get("hallucinated_objects", [])) > 3
            or not cons.get("passes_threshold", True)
        )
        if not needs_fix: break

        history.append(f"Iter {i+1}: conf={conf.get('confidence_score',0):.3f}, "
                       f"cmcs={cons.get('cmcs_score',0):.3f}, "
                       f"hal={gnd.get('hallucinated_objects', [])}")

        prompt = build_constrained_prompt(
            query, ctx=retr.get("contextual_hints", ""),
            verified=gnd.get("verified_objects", []),
            hallucinated=gnd.get("hallucinated_objects", []),
            iteration=i + 1,
        )
        lang = language_generator.run(image, query, constrained_prompt=prompt,
                                     hallucinated_objects=gnd.get("hallucinated_objects", []))
        draft_response = lang.get("draft_response", "")
        token_scores = lang.get("token_scores", [])
        conf = confidence_agent.run(token_scores, draft_response, vis["image_features"])
        gnd = grounding_agent.run(image, draft_response)
        resp = gnd.get("grounded_response", draft_response)
        if not resp or len(resp.strip()) < 5: resp = draft_response
        cons = consistency_agent.run(vis["image_features"], resp, image)

    # Final
    result = final_response_agent.run(lang, conf, retr, gnd, cons,
                                     iterations=len(history), history=history)
    result["final_answer"] = result.get("final_answer", draft_response)
    result["confidence_score"] = result.get("confidence_score", conf.get("confidence_score", 0.0))
    result["cmcs_score"] = result.get("cmcs_score", cons.get("cmcs_score", 0.0))
    result["verified_objects"] = gnd.get("verified_objects", [])
    result["hallucinated_objects"] = gnd.get("hallucinated_objects", [])
    result["hallucination_flag"] = len(result["hallucinated_objects"]) > 2
    result["processing_time"] = round(time.time() - t0, 2)
    result["match_details"] = gnd.get("match_details", [])

    return result

if __name__ == "__main__":
    from utils import load_image
    import sys
    if len(sys.argv) > 1:
        img_path = sys.argv[1]
        img = load_image(img_path)
        res = run_pipeline(img)
        print("Final Result:", res["final_answer"])
    else:
        print("Usage: python pipeline.py <image_path>")

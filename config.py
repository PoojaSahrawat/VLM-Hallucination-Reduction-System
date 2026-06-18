import os

DEVICE      = "cuda" if __import__("torch").cuda.is_available() else "cpu"
TORCH_DTYPE = __import__("torch").float16 if DEVICE == "cuda" else __import__("torch").float32

CLIP_MODEL_NAME  = "openai/clip-vit-base-patch32"
BLIP2_MODEL_NAME = "Salesforce/blip2-opt-2.7b"
DETR_MODEL_NAME  = "facebook/detr-resnet-50"

COCO_ROOT              = "/kaggle/input/coco-2017-dataset/coco2017"
COCO_TRAIN_IMAGES      = os.path.join(COCO_ROOT, "train2017")
COCO_VAL_IMAGES        = os.path.join(COCO_ROOT, "val2017")
COCO_TRAIN_ANNOTATIONS = os.path.join(COCO_ROOT, "annotations/captions_train2017.json")
COCO_VAL_ANNOTATIONS   = os.path.join(COCO_ROOT, "annotations/captions_val2017.json")
COCO_INSTANCES_TRAIN   = os.path.join(COCO_ROOT, "annotations/instances_train2017.json")
COCO_INSTANCES_VAL     = os.path.join(COCO_ROOT, "annotations/instances_val2017.json")
OUTPUT_DIR     = "/kaggle/working/outputs"
MODEL_SAVE_DIR = "/kaggle/working/models"

# Thresholds
CONFIDENCE_THRESHOLD           = 0.65
CONFIDENCE_LOW_RATIO_LIMIT     = 0.3
CMCS_THRESHOLD                 = 0.40
GROUNDING_SIMILARITY_THRESHOLD = 0.60
RETRIEVAL_TOP_K                = 5
MAX_CORRECTION_ITERATIONS      = 3
CONFIDENCE_BOOST_PER_ITERATION = 0.05
CMCS_BOOST_PER_ITERATION       = 0.02

# Training
CLASSIFIER_HIDDEN_DIM    = 512
CLASSIFIER_DROPOUT       = 0.3
CMCS_HIDDEN_DIM          = 512
CMCS_DROPOUT             = 0.2
NUM_TRAINING_SAMPLES     = 10000
NUM_VALIDATION_SAMPLES   = 2000
HALLUCINATION_INJECTION_RATE = 0.5

# Generation
MAX_NEW_TOKENS     = 150
NUM_BEAMS          = 3
TEMPERATURE        = 0.7
TOP_P              = 0.9
REPETITION_PENALTY = 1.2

COCO_CATEGORIES = [
    "person","bicycle","car","motorcycle","airplane","bus","train","truck",
    "boat","traffic light","fire hydrant","stop sign","parking meter","bench",
    "bird","cat","dog","horse","sheep","cow","elephant","bear","zebra",
    "giraffe","backpack","umbrella","handbag","tie","suitcase","frisbee",
    "skis","snowboard","sports ball","kite","baseball bat","baseball glove",
    "skateboard","surfboard","tennis racket","bottle","wine glass","cup",
    "fork","knife","spoon","bowl","banana","apple","sandwich","orange",
    "broccoli","carrot","hot dog","pizza","donut","cake","chair","couch",
    "potted plant","bed","dining table","toilet","tv","laptop","mouse",
    "remote","keyboard","cell phone","microwave","oven","toaster","sink",
    "refrigerator","book","clock","vase","scissors","teddy bear","hair drier",
    "toothbrush"
]
COCO_CATEGORIES_SET = set(COCO_CATEGORIES)

COCO_SYNONYMS = {
    "person": ["man", "woman", "boy", "girl", "child", "kid", "people", "player",
               "rider", "pedestrian", "human", "guy", "lady", "gentleman",
               "men", "women", "children", "kids"],
    "bicycle": ["bike", "cycle", "bicycles", "bikes"],
    "car": ["automobile", "vehicle", "sedan", "suv", "cars", "vehicles"],
    "motorcycle": ["motorbike", "motorcycles"],
    "airplane": ["plane", "jet", "aircraft", "aeroplane", "airplanes"],
    "bus": ["coach", "buses"],
    "train": ["locomotive", "railway", "trains"],
    "truck": ["lorry", "pickup", "trucks"],
    "boat": ["ship", "vessel", "yacht", "sailboat", "boats"],
    "traffic light": ["stoplight", "signal"],
    "fire hydrant": ["hydrant"],
    "stop sign": [],
    "bench": ["benches", "park bench"],
    "bird": ["pigeon", "sparrow", "eagle", "parrot", "seagull", "birds"],
    "cat": ["kitten", "kitty", "feline", "cats"],
    "dog": ["puppy", "hound", "canine", "pup", "dogs"],
    "horse": ["pony", "stallion", "mare", "horses"],
    "sheep": ["lamb", "lambs"],
    "cow": ["cattle", "bull", "calf", "cows"],
    "elephant": ["elephants"],
    "bear": ["bears"],
    "zebra": ["zebras"],
    "giraffe": ["giraffes"],
    "backpack": ["rucksack", "bag", "backpacks"],
    "umbrella": ["parasol", "umbrellas"],
    "handbag": ["purse", "handbags"],
    "tie": ["necktie", "ties"],
    "suitcase": ["luggage", "baggage", "suitcases"],
    "frisbee": ["disc"],
    "skis": ["ski"],
    "snowboard": [],
    "sports ball": ["ball", "football", "soccer ball", "basketball", "baseball",
                    "tennis ball", "balls"],
    "kite": ["kites"],
    "baseball bat": ["bat"],
    "baseball glove": ["glove", "mitt"],
    "skateboard": [],
    "surfboard": [],
    "tennis racket": ["racket", "racquet"],
    "bottle": ["bottles"],
    "wine glass": ["glass", "wineglass", "goblet", "glasses"],
    "cup": ["mug", "cups", "mugs"],
    "fork": ["forks"],
    "knife": ["knives"],
    "spoon": ["spoons"],
    "bowl": ["bowls"],
    "banana": ["bananas"],
    "apple": ["apples"],
    "sandwich": ["sub", "burger", "hamburger"],
    "orange": ["oranges"],
    "broccoli": [],
    "carrot": ["carrots"],
    "hot dog": ["hotdog"],
    "pizza": ["pizzas"],
    "donut": ["doughnut", "donuts"],
    "cake": ["cakes"],
    "chair": ["chairs", "stool"],
    "couch": ["sofa", "loveseat", "couches", "sofas", "settee"],
    "potted plant": ["plant", "flower pot", "houseplant", "plants", "flowers"],
    "bed": ["beds"],
    "dining table": ["table", "desk", "counter", "tables"],
    "toilet": ["toilets"],
    "tv": ["television", "monitor", "screen", "televisions", "monitors",
           "screens", "display"],
    "laptop": ["notebook", "computer", "laptops", "computers"],
    "mouse": ["mice"],
    "remote": ["remote control", "remotes"],
    "keyboard": ["keyboards"],
    "cell phone": ["phone", "cellphone", "mobile", "smartphone", "phones"],
    "microwave": ["microwaves"],
    "oven": ["stove", "ovens"],
    "toaster": ["toasters"],
    "sink": ["sinks"],
    "refrigerator": ["fridge", "refrigerators", "fridges"],
    "book": ["books"],
    "clock": ["watch", "clocks"],
    "vase": ["vases"],
    "scissors": [],
    "teddy bear": ["teddy", "stuffed animal"],
    "hair drier": ["hair dryer", "dryer", "blowdryer"],
    "toothbrush": ["toothbrushes"],
}

_WORD_TO_COCO = {}
for _cat, _syns in COCO_SYNONYMS.items():
    _WORD_TO_COCO[_cat.lower()] = _cat
    for _w in _cat.lower().split():
        _WORD_TO_COCO[_w] = _cat
    for _syn in _syns:
        _WORD_TO_COCO[_syn.lower()] = _cat

_COCO_MATCHABLE = set(_WORD_TO_COCO.keys())

def word_to_coco_category(word):
    return _WORD_TO_COCO.get(word.lower().strip())

def is_coco_matchable(word):
    w = word.lower().strip()
    if w in _COCO_MATCHABLE:
        return True
    for mw_cat in COCO_SYNONYMS:
        if " " in mw_cat and mw_cat in w:
            return True
    return False

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT_DIR / "dataset"
MODELS_DIR = ROOT_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)

ZIP_FILE = DATASET_DIR / "archive (33).zip"
EXTRACT_PATH = DATASET_DIR / "sogou_dataset"
BASE_PATH = (
    EXTRACT_PATH /
    "SogouC.reduced" /
    "Reduced"
)
SELECTED_CLASSES = ["C000008", "C000020", "C000013", "C000010", "C000023"]

LABEL_MAP = {
    "C000008": "Finance",
    "C000020": "Education",
    "C000013": "Health",
    "C000010": "Internet",
    "C000023": "Culture"
}

RANDOM_STATE = 16
TEST_SIZE = 0.3

MAX_FEATURES = 8000
NGRAM_RANGE = (1, 2)
MIN_DF = 2
MAX_DF = 0.95

TOP_K_FEATURES = 5000

N_FIREFLIES = 5
MAX_ITER = 10
ALPHA0 = 0.20
ALPHA_MIN = 0.01
BETA0 = 2.0
GAMMA = 1.0
CV_FOLDS = 3

C_RANGE = (-1, 3)
GAMMA_RANGE = (-4, 1)

SVM_KERNEL = "rbf"

SVM_MODEL_FILE = MODELS_DIR / "svm.pkl"
FA_MODEL_FILE = MODELS_DIR / "fa_svm.pkl"
IFA_MODEL_FILE = MODELS_DIR / "ifa_svm.pkl"
TFIDF_FILE = MODELS_DIR / "tfidf.pkl"
SELECTOR_FILE = MODELS_DIR / "selector.pkl"
LABEL_ENCODER_FILE = MODELS_DIR / "label_encoder.pkl"
BEST_PARAMS_FILE = MODELS_DIR / "best_params.json"
METRICS_FILE = MODELS_DIR / "metrics.json"
HISTORY_FILE = MODELS_DIR / "history.pkl"

LINE = "=" * 70
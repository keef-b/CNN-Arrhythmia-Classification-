from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw" / "mit-bih-arrhythmia-database-1.0.0"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "ecg_cnn.pth"

RECORDS = [
    "100", "101", "102", "103", "104", "105", "106", "107", "108", "109",
    "111", "112", "113", "114", "115", "116", "117", "118", "119", "121",
    "122", "123", "124", "200", "201", "202", "203", "205", "207", "208",
    "209", "210", "212", "213", "214", "215", "217", "219", "220", "221",
    "222", "223", "228", "230", "231", "232", "233", "234",
]

WINDOW = 180
HALF_WINDOW = WINDOW // 2

LABEL_MAP = {
    "N": 0,
    "L": 1,
    "R": 2,
    "V": 3,
    "A": 4,
}

CLASS_NAMES = {
    0: "Normal beat",
    1: "Left bundle branch block beat",
    2: "Right bundle branch block beat",
    3: "Premature ventricular contraction",
    4: "Atrial premature beat",
}


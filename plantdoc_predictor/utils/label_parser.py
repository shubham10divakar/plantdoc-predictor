# PlantDoc (28-class) labels do not follow the PlantVillage 'Crop___Disease'
# format, so they are looked up here: label -> (crop, disease or None = healthy).
PLANTDOC_LABELS = {
    "Apple_Scab_Leaf": ("Apple", "Apple scab"),
    "Apple_leaf": ("Apple", None),
    "Apple_rust_leaf": ("Apple", "Rust"),
    "Bell_pepper_leaf": ("Bell pepper", None),
    "Bell_pepper_leaf_spot": ("Bell pepper", "Leaf spot"),
    "Blueberry_leaf": ("Blueberry", None),
    "Cherry_leaf": ("Cherry", None),
    "Corn_Gray_leaf_spot": ("Corn", "Gray leaf spot"),
    "Corn_leaf_blight": ("Corn", "Leaf blight"),
    "Corn_rust_leaf": ("Corn", "Rust"),
    "Peach_leaf": ("Peach", None),
    "Potato_leaf_early_blight": ("Potato", "Early blight"),
    "Potato_leaf_late_blight": ("Potato", "Late blight"),
    "Raspberry_leaf": ("Raspberry", None),
    "Soyabean_leaf": ("Soybean", None),
    "Squash_Powdery_mildew_leaf": ("Squash", "Powdery mildew"),
    "Strawberry_leaf": ("Strawberry", None),
    "Tomato_Early_blight_leaf": ("Tomato", "Early blight"),
    "Tomato_Septoria_leaf_spot": ("Tomato", "Septoria leaf spot"),
    "Tomato_leaf": ("Tomato", None),
    "Tomato_leaf_bacterial_spot": ("Tomato", "Bacterial spot"),
    "Tomato_leaf_late_blight": ("Tomato", "Late blight"),
    "Tomato_leaf_mosaic_virus": ("Tomato", "Mosaic virus"),
    "Tomato_leaf_yellow_virus": ("Tomato", "Yellow leaf curl virus"),
    "Tomato_mold_leaf": ("Tomato", "Leaf mold"),
    "Tomato_two_spotted_spider_mites_leaf": ("Tomato", "Two-spotted spider mites"),
    "grape_leaf": ("Grape", None),
    "grape_leaf_black_rot": ("Grape", "Black rot"),
}


# Other datasets whose labels carry no crop prefix (1.3.0+, LoopMobileNetV4-M
# models). Keyed by registry dataset key; label -> (crop, disease or None).
DATASET_LABELS = {
    "cassava": {
        "Cassava Bacterial Blight (CBB)": ("Cassava", "Bacterial blight"),
        "Cassava Brown Streak Disease (CBSD)": ("Cassava", "Brown streak disease"),
        "Cassava Green Mottle (CGM)": ("Cassava", "Green mottle"),
        "Cassava Mosaic Disease (CMD)": ("Cassava", "Mosaic disease"),
        "Healthy": ("Cassava", None),
    },
    "plant_pathology_2020": {
        "healthy": ("Apple", None),
        "multiple_diseases": ("Apple", "Multiple diseases"),
        "rust": ("Apple", "Rust"),
        "scab": ("Apple", "Scab"),
    },
    "rice_leaf_bd": {
        "Blast": ("Rice", "Blast"),
        "Brown spot": ("Rice", "Brown spot"),
        "Healthy": ("Rice", None),
        "Leaf smut": ("Rice", "Leaf smut"),
        "Rice Tungro": ("Rice", "Tungro"),
        "Sheath blight": ("Rice", "Sheath blight"),
    },
}

# PlantWild (89 classes, lowercase '<crop> <disease>' or '<crop> leaf' = healthy).
# Longest crop prefix wins ('bell pepper' before 'pepper').
PLANTWILD_CROPS = {
    "apple": "Apple", "banana": "Banana", "basil": "Basil", "bean": "Bean", "bell pepper": "Bell pepper",
    "blueberry": "Blueberry", "broccoli": "Broccoli", "cabbage": "Cabbage", "carrot": "Carrot",
    "cauliflower": "Cauliflower", "celery": "Celery", "cherry": "Cherry", "citrus": "Citrus",
    "coffee": "Coffee", "corn": "Corn", "cucumber": "Cucumber", "eggplant": "Eggplant", "garlic": "Garlic",
    "ginger": "Ginger", "grapevine": "Grape", "grape": "Grape", "lettuce": "Lettuce", "maple": "Maple",
    "peach": "Peach", "plum": "Plum", "potato": "Potato", "raspberry": "Raspberry", "rice": "Rice",
    "soybean": "Soybean", "squash": "Squash", "strawberry": "Strawberry", "tobacco": "Tobacco",
    "tomato": "Tomato", "zucchini": "Zucchini",
}


def _parse_plantwild(label):
    for key in sorted(PLANTWILD_CROPS, key=len, reverse=True):
        if label == key or label.startswith(key + " "):
            rest = label[len(key):].strip()
            if key == "grapevine":                      # 'grapevine leafroll disease'
                rest = label
            disease = None if rest in ("", "leaf") else rest[0].upper() + rest[1:]
            return PLANTWILD_CROPS[key], disease
    return None


def _lookup(label, dataset):
    """(crop, disease) from the dataset tables, or None. Without a dataset a label is only resolved
    when every table that has it agrees on the crop ('Healthy' is in cassava and rice_leaf_bd)."""
    if dataset == "plantwild":
        return _parse_plantwild(label)
    if dataset in DATASET_LABELS:
        return DATASET_LABELS[dataset].get(label)
    if dataset is not None:
        return None
    hits = {t[label] for t in DATASET_LABELS.values() if label in t}
    if len(hits) == 1:
        return hits.pop()
    if hits:                                            # ambiguous crop, same health status
        diseases = {d for _, d in hits}
        return (None, diseases.pop()) if len(diseases) == 1 else None
    if label == label.lower() and " " in label:        # PlantWild style
        return _parse_plantwild(label)
    return None


def parse_label(label, dataset=None):
    """
    Parse a label string into structured fields.

    PlantVillage format: 'Crop___Disease_name' or 'Crop___healthy'.
    PlantDoc labels (e.g. 'Tomato_leaf_late_blight') are looked up in PLANTDOC_LABELS.
    Cassava, Plant Pathology 2020, Rice Leaf BD and PlantWild labels are looked up
    per dataset; pass `dataset` (registry key) to resolve labels such as 'Healthy'
    that several datasets share.

    Returns
    -------
    dict with keys: crop (str), disease (str or None), is_healthy (bool)
    """
    if not label or label == "unknown":
        return {"crop": None, "disease": None, "is_healthy": None}

    if label in PLANTDOC_LABELS:
        crop, disease = PLANTDOC_LABELS[label]
        return {"crop": crop, "disease": disease, "is_healthy": disease is None}

    hit = _lookup(label, dataset)
    if hit is not None:
        crop, disease = hit
        return {"crop": crop, "disease": disease, "is_healthy": disease is None}

    if "___" not in label:
        return {"crop": label.replace("_", " "), "disease": None, "is_healthy": False}

    crop_raw, disease_raw = label.split("___", 1)
    crop = crop_raw.replace("_", " ")

    if disease_raw.lower() == "healthy":
        return {"crop": crop, "disease": None, "is_healthy": True}

    disease = disease_raw.replace("_", " ")
    return {"crop": crop, "disease": disease, "is_healthy": False}

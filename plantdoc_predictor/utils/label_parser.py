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


def parse_label(label):
    """
    Parse a PlantVillage or PlantDoc label string into structured fields.

    PlantVillage format: 'Crop___Disease_name' or 'Crop___healthy'.
    PlantDoc labels (e.g. 'Tomato_leaf_late_blight') are looked up in PLANTDOC_LABELS.

    Returns
    -------
    dict with keys: crop (str), disease (str or None), is_healthy (bool)
    """
    if not label or label == "unknown":
        return {"crop": None, "disease": None, "is_healthy": None}

    if label in PLANTDOC_LABELS:
        crop, disease = PLANTDOC_LABELS[label]
        return {"crop": crop, "disease": disease, "is_healthy": disease is None}

    if "___" not in label:
        return {"crop": label.replace("_", " "), "disease": None, "is_healthy": False}

    crop_raw, disease_raw = label.split("___", 1)
    crop = crop_raw.replace("_", " ")

    if disease_raw.lower() == "healthy":
        return {"crop": crop, "disease": None, "is_healthy": True}

    disease = disease_raw.replace("_", " ")
    return {"crop": crop, "disease": disease, "is_healthy": False}

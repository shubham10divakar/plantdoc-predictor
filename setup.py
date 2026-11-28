from setuptools import setup, find_packages
import io

# --- Read README.md safely (UTF-8 encoding fixes emoji/Unicode errors) ---
with io.open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="plantdoc-predictor",
    version="1.3.0",
    author="Subham Divakar",
    author_email="shubham.divakar@gmail.com",
    description="A Python library for predicting plant diseases from leaf images across multiple datasets (PlantVillage, PlantDoc, Rice, Cassava, Plant Pathology 2020, PlantWild and more) using pre-trained or custom deep learning models.",
    long_description=long_description,
    long_description_content_type="text/markdown",  # ⬅️ ensures PyPI renders README properly
    url="https://github.com/shubham10divakar/plantdoc-predictor",  # ⬅️ optional but good practice
    packages=find_packages(),
    include_package_data=True,
    install_requires=[
        # Core
        "numpy>=1.21.0",
        "Pillow>=9.0.0",
        "requests>=2.25.0",
        "tqdm>=4.60.0",
        "click>=8.0.0",

        # PyTorch stack (for Swin, ViT, timm models)
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "timm>=1.0.9",

        # CLIP guard (GuardedPredictor)
        "transformers>=4.30.0",

        # TensorFlow stack (for older models)
        "tensorflow>=2.10.0",
    ],
    entry_points={
        "console_scripts": [
            "plantdoc=plantdoc_predictor.cli:cli",
        ],
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "Operating System :: OS Independent",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    python_requires=">=3.8",
)

"""
PlantDoc CLI — Command-line interface for plantdoc-predictor.

Usage:
    plantdoc models
    plantdoc predict leaf.jpg
    plantdoc predict leaf.jpg --model densenet169_v1 --top-k 3
    plantdoc predict leaf.jpg --json
    plantdoc predict leaf.jpg --guard --guard-threshold 0.5
    plantdoc predict ./images/ --output results.csv
    plantdoc explain leaf.jpg --save-to cam.jpg
"""

import csv
import json
import os
import sys
import click


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _bar(conf, width=8):
    return "█" * round(conf * width)


def _color(conf):
    if conf >= 0.80:
        return "green"
    elif conf >= 0.50:
        return "yellow"
    return "red"


def _divider():
    click.echo("  " + "─" * 57)


def _export(results, output_path):
    ext = os.path.splitext(output_path)[1].lower()

    if ext == ".json":
        with open(output_path, "w") as f:
            json.dump(results, f, indent=2)

    elif ext == ".csv":
        if not results:
            return
        fieldnames = [k for k in results[0].keys() if k != "top_k"]
        with open(output_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(results)

    else:
        click.echo(click.style(f"  Unknown format '{ext}'. Use .csv or .json.", fg="yellow"))


# ---------------------------------------------------------------------------
# CLI group
# ---------------------------------------------------------------------------

@click.group()
@click.version_option(package_name="plantdoc-predictor")
def cli():
    """PlantDoc Predictor — plant disease detection from leaf images."""
    pass


# ---------------------------------------------------------------------------
# plantdoc models
# ---------------------------------------------------------------------------

@cli.command("models")
@click.option("--dataset", "-d", default=None, help="Filter models by dataset (e.g. rice).")
def models_cmd(dataset):
    """List all available pre-trained models."""
    from plantdoc_predictor.predictor import load_model_registry

    registry = load_model_registry()
    if dataset:
        registry = [m for m in registry if m.get("dataset", "").lower() == dataset.lower()]

    title = "Available Models" + (f" — dataset '{dataset}'" if dataset else "")
    click.echo()
    click.echo(f"  {title} ({len(registry)})")
    _divider()
    click.echo(f"  {'NAME':<24} {'DATASET':<14} {'FRAMEWORK':<10} {'INPUT':<10} ACCURACY")
    _divider()

    if not registry:
        click.echo(click.style(f"  No models found for dataset '{dataset}'.", fg="yellow"))
        _divider()
        click.echo()
        return

    for m in registry:
        acc = f"{m.get('accuracy', 0) * 100:.2f}%" if "accuracy" in m else "N/A"
        size = f"{m['input_size'][0]}x{m['input_size'][1]}"
        fw = m.get("framework", "keras")
        ds = m.get("dataset", "?")
        click.echo(f"  {m['name']:<24} {ds:<14} {fw:<10} {size:<10} {acc}")

    _divider()
    click.echo()


# ---------------------------------------------------------------------------
# plantdoc datasets
# ---------------------------------------------------------------------------

@cli.command("datasets")
def datasets_cmd():
    """List all supported datasets and their default model."""
    from plantdoc_predictor.predictor import load_datasets, load_model_registry

    datasets = load_datasets()
    registry = load_model_registry()

    click.echo()
    click.echo(f"  Supported Datasets ({len(datasets)})")
    _divider()
    click.echo(f"  {'KEY':<14} {'NAME':<22} {'CLASSES':<8} {'MODELS':<7} DEFAULT MODEL")
    _divider()

    for key, info in datasets.items():
        n_models = sum(1 for m in registry if m.get("dataset") == key)
        name = info.get("display_name", key)
        n_classes = str(info.get("num_classes", "?"))
        default_model = info.get("default_model", "?")
        click.echo(f"  {key:<14} {name:<22} {n_classes:<8} {n_models:<7} {default_model}")

    _divider()
    click.echo()


# ---------------------------------------------------------------------------
# plantdoc predict
# ---------------------------------------------------------------------------

@cli.command("predict")
@click.argument("input_path")
@click.option("--model",  "-m", default=None,                                 help="Model name from registry. Overrides --dataset.")
@click.option("--dataset", "-d", default=None,                                help="Dataset to use (e.g. rice). Picks that dataset's default model. Defaults to plantvillage.")
@click.option("--top-k", "-k", default=1, show_default=True, type=int,       help="Number of top predictions.")
@click.option("--output", "-o", default=None,                                 help="Save batch results (.csv or .json).")
@click.option("--json",  "as_json", is_flag=True,                             help="Print result as JSON (single image).")
@click.option("--guard", is_flag=True,                                        help="Reject non-leaf images via the CLIP guard (GuardedPredictor).")
@click.option("--guard-threshold", default=0.5, show_default=True, type=float, help="CLIP leaf-score cutoff (used with --guard).")
@click.option("--min-confidence", default=0.0, show_default=True, type=float,  help="Disease-model confidence floor (used with --guard).")
def predict_cmd(input_path, model, dataset, top_k, output, as_json, guard, guard_threshold, min_confidence):
    """Predict disease from IMAGE path or FOLDER (auto-detects batch mode)."""
    if os.path.isdir(input_path):
        _batch(input_path, model, dataset, top_k, output, guard, guard_threshold, min_confidence)
    else:
        _single(input_path, model, dataset, top_k, as_json, guard, guard_threshold, min_confidence)


# ---------------------------------------------------------------------------
# Single-image prediction
# ---------------------------------------------------------------------------

def _single(input_path, model_name, dataset, top_k, as_json,
            guard=False, guard_threshold=0.5, min_confidence=0.0):
    try:
        if guard:
            from plantdoc_predictor import GuardedPredictor
            p = GuardedPredictor(
                model_name=model_name,
                dataset=dataset,
                guard_threshold=guard_threshold,
                min_confidence=min_confidence,
                verbose=False,
            )
        else:
            from plantdoc_predictor import Predictor
            p = Predictor(model_name=model_name, dataset=dataset, verbose=False)
        result = p.predict(input_path, top_k=max(top_k, 1))
    except Exception as e:
        click.echo(click.style(f"  Error: {e}", fg="red"), err=True)
        sys.exit(1)

    if as_json:
        click.echo(json.dumps(result))
        return

    click.echo()
    click.echo(f"  Model  : {result['model']}")
    click.echo(f"  Image  : {input_path}")
    if guard:
        click.echo(f"  Guard  : score={result['guard_score']}  (threshold {guard_threshold})")
    _divider()

    # Guard rejection (non-leaf) — nothing to rank.
    if guard and not result.get("is_leaf", True):
        click.echo("  " + click.style("✗ Rejected — image does not look like a plant leaf", fg="red"))
        _divider()
        click.echo()
        return

    preds = result.get(
        "top_k",
        [{"label": result["label"], "confidence": result["confidence"]}]
    )

    for i, pred in enumerate(preds, 1):
        conf = pred["confidence"]
        if conf is None:
            click.echo(f"  #{i}  {pred['label']:<45} " + click.style("  N/A", fg="red"))
            continue
        click.echo(
            f"  #{i}  {pred['label']:<45} "
            + click.style(f"{conf * 100:5.1f}%", fg=_color(conf))
            + f"  {_bar(conf)}"
        )

    _divider()
    click.echo()


# ---------------------------------------------------------------------------
# Batch prediction (folder)
# ---------------------------------------------------------------------------

def _batch(input_path, model_name, dataset, top_k, output,
           guard=False, guard_threshold=0.5, min_confidence=0.0):
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
    images = sorted([
        os.path.join(input_path, f)
        for f in os.listdir(input_path)
        if os.path.splitext(f)[1].lower() in exts
    ])

    if not images:
        click.echo(click.style("  No images found in folder.", fg="yellow"))
        return

    try:
        if guard:
            from plantdoc_predictor import GuardedPredictor
            p = GuardedPredictor(
                model_name=model_name,
                dataset=dataset,
                guard_threshold=guard_threshold,
                min_confidence=min_confidence,
                verbose=False,
            )
        else:
            from plantdoc_predictor import Predictor
            p = Predictor(model_name=model_name, dataset=dataset, verbose=False)
    except Exception as e:
        click.echo(click.style(f"  Error loading model: {e}", fg="red"), err=True)
        sys.exit(1)

    # model_name may have been None (resolved from dataset) — show what loaded.
    resolved_name = getattr(p, "model_name", model_name)

    click.echo()
    click.echo(f"  Model  : {resolved_name}" + ("  (guarded)" if guard else ""))
    click.echo(f"  Images : {len(images)} found")
    _divider()

    results = []
    for idx, img_path in enumerate(images, 1):
        fname = os.path.basename(img_path)
        try:
            result = p.predict(img_path, top_k=top_k)
            result["input"] = img_path
            result["error"] = None
            results.append(result)
            conf = result["confidence"]
            if conf is None:
                conf_str = click.style("  N/A", fg="red")
            else:
                conf_str = click.style(f"{conf * 100:5.1f}%", fg=_color(conf))
            click.echo(
                f"  [{idx}/{len(images)}]  {fname:<28} {str(result['label']):<42} "
                + conf_str
            )
        except Exception as e:
            results.append({"input": img_path, "label": None, "confidence": None, "error": str(e)})
            click.echo(
                f"  [{idx}/{len(images)}]  {fname:<28} "
                + click.style(f"ERROR: {e}", fg="red")
            )

    _divider()

    if output:
        _export(results, output)
        click.echo(click.style(f"  ✓ Done — {len(images)} images  |  Saved to {output}", fg="green"))
    else:
        click.echo(click.style(f"  ✓ Done — {len(images)} images", fg="green"))

    click.echo()


# ---------------------------------------------------------------------------
# plantdoc explain  (Grad-CAM)
# ---------------------------------------------------------------------------

@cli.command("explain")
@click.argument("image_path")
@click.option("--model", "-m", default=None,                                  help="Model name from registry. Overrides --dataset.")
@click.option("--dataset", "-d", default=None,                                help="Dataset to use (e.g. rice). Defaults to plantvillage.")
@click.option("--save-to", "-s", default="gradcam.jpg", show_default=True,   help="Path to write the heatmap overlay.")
@click.option("--layer", "-l", default=None,                                  help="Target conv layer (default: auto-detect last conv).")
@click.option("--class-index", default=None, type=int,                        help="Class index to explain (default: predicted class).")
@click.option("--alpha", default=0.4, show_default=True, type=float,          help="Heatmap blend strength (0-1).")
@click.option("--json", "as_json", is_flag=True,                              help="Print result as JSON.")
def explain_cmd(image_path, model, dataset, save_to, layer, class_index, alpha, as_json):
    """Generate a Grad-CAM heatmap explaining the prediction for IMAGE."""
    if os.path.isdir(image_path):
        click.echo(click.style("  explain works on a single image, not a folder.", fg="yellow"), err=True)
        sys.exit(1)

    try:
        from plantdoc_predictor import ExplainablePredictor
        ep = ExplainablePredictor(model_name=model, dataset=dataset, verbose=False)
        result = ep.explain(
            image_path,
            save_to=save_to,
            layer_name=layer,
            class_index=class_index,
            alpha=alpha,
        )
    except NotImplementedError:
        target = model or (f"the '{dataset}' default model" if dataset else "this model")
        click.echo(click.style(
            f"  Grad-CAM is not supported for {target} — it is a PyTorch model.\n"
            f"  Grad-CAM currently works on Keras models only "
            f"(e.g. densenet169_v1, convnext_small_v1, rec_add_attention_v1).\n"
            f"  Note: all rice models are PyTorch, so Grad-CAM is not available for them yet.\n"
            f"  Run 'plantdoc models' to see which framework each model uses.",
            fg="yellow"), err=True)
        sys.exit(1)
    except Exception as e:
        click.echo(click.style(f"  Error: {e}", fg="red"), err=True)
        sys.exit(1)

    if as_json:
        click.echo(json.dumps(result))
        return

    conf = result["confidence"]
    click.echo()
    click.echo(f"  Model   : {result['model']}")
    click.echo(f"  Image   : {image_path}")
    _divider()
    click.echo(f"  Class   : {result['label']}  " + click.style(f"{conf * 100:.1f}%", fg=_color(conf)))
    click.echo(f"  Layer   : {result['layer_name']}")
    click.echo("  " + click.style(f"✓ Heatmap saved → {result.get('heatmap_path', save_to)}", fg="green"))
    _divider()
    click.echo()

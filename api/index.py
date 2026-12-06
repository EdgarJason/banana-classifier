import os
import io
import warnings
import numpy as np
from PIL import Image
from flask import Flask, request, jsonify

# --- Environment & Warnings Configuration ---
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

app = Flask(__name__)
try:
    from flask_cors import CORS
    CORS(app)
except ImportError:
    @app.after_request
    def add_cors_headers(response):
        response.headers.add("Access-Control-Allow-Origin", "*")
        response.headers.add("Access-Control-Allow-Headers", "Content-Type,Authorization")
        response.headers.add("Access-Control-Allow-Methods", "GET,PUT,POST,DELETE,OPTIONS")
        return response

# --- Optional Pandas Import ---
try:
    import pandas as pd
except ImportError:
    pd = None

# --- Interpreter Helper ---
try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:
    try:
        from tflite_runtime.interpreter import Interpreter
    except ImportError:
        try:
            import tensorflow as tf
            Interpreter = tf.lite.Interpreter
        except Exception:
            Interpreter = None

# --- Path Configurations ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def find_model_path(filename):
    search_dirs = [
        os.path.join(BASE_DIR, "models"),
        os.path.join(BASE_DIR, "api", "models"),
        os.path.join(BASE_DIR, "..", "models"),
        os.path.join(BASE_DIR, "..", "api", "models"),
        os.path.join(os.getcwd(), "models"),
        os.path.join(os.getcwd(), "api", "models"),
        os.path.join(os.getcwd(), "banana-classifier", "api", "models"),
        os.path.join("/var/task", "models"),
        os.path.join("/var/task", "api", "models"),
    ]
    for d in search_dirs:
        p = os.path.join(d, filename)
        if os.path.exists(p):
            return p
    return os.path.join(BASE_DIR, "models", filename)

TFLITE_RAW_PATH = find_model_path("best_finetuned_model.tflite")
TFLITE_MIXED_PATH = find_model_path("best_mixed_model.tflite")
JOBLIB_MODEL_PATH = find_model_path("best_model.joblib")

CLASS_NAMES = ["half_ripe", "ripe", "unripe"]

# --- Global Model In-Memory Cache ---
model_pcd_ml = None
interp_raw = None
interp_mixed = None
load_errors = {}

def load_all_models():
    global model_pcd_ml, interp_raw, interp_mixed, load_errors

    if os.path.exists(JOBLIB_MODEL_PATH):
        try:
            import joblib
            model_pcd_ml = joblib.load(JOBLIB_MODEL_PATH)
            if hasattr(model_pcd_ml, "named_steps"):
                imp = model_pcd_ml.named_steps.get("imputer")
                if imp and not hasattr(imp, "_fill_dtype"):
                    imp._fill_dtype = np.float64
            load_errors.pop("pcd_ml", None)
            print(f"[OK] PCD+ML Model loaded from: {JOBLIB_MODEL_PATH}")
        except Exception as e:
            load_errors["pcd_ml"] = str(e)
            print(f"[ERROR] PCD+ML load error: {e}")
    else:
        load_errors["pcd_ml"] = f"File {os.path.basename(JOBLIB_MODEL_PATH)} not found"

    if Interpreter is not None:
        if os.path.exists(TFLITE_RAW_PATH):
            try:
                interp_raw = Interpreter(model_path=TFLITE_RAW_PATH)
                interp_raw.allocate_tensors()
                load_errors.pop("raw_mobilenet", None)
            except Exception as e:
                load_errors["raw_mobilenet"] = str(e)
                print(f"[ERROR] Raw TFLite load error: {e}")
        else:
            load_errors["raw_mobilenet"] = f"File {os.path.basename(TFLITE_RAW_PATH)} not found"

        if os.path.exists(TFLITE_MIXED_PATH):
            try:
                interp_mixed = Interpreter(model_path=TFLITE_MIXED_PATH)
                interp_mixed.allocate_tensors()
                load_errors.pop("pcd_mobilenet", None)
            except Exception as e:
                load_errors["pcd_mobilenet"] = str(e)
                print(f"[ERROR] Mixed TFLite load error: {e}")
        else:
            load_errors["pcd_mobilenet"] = f"File {os.path.basename(TFLITE_MIXED_PATH)} not found"

load_all_models()

# --- Section: Pure NumPy Otsu & Feature Extraction ---
def compute_otsu_threshold(gray_arr):
    hist, _ = np.histogram(gray_arr, bins=256, range=(0, 256))
    total = gray_arr.size
    current_max, threshold = 0, 0
    sum_total = np.dot(np.arange(256), hist)
    sum_b, weight_b = 0, 0
    for i in range(256):
        weight_b += hist[i]
        if weight_b == 0:
            continue
        weight_f = total - weight_b
        if weight_f == 0:
            break
        sum_b += i * hist[i]
        m_b = sum_b / weight_b
        m_f = (sum_total - sum_b) / weight_f
        between_var = weight_b * weight_f * (m_b - m_f) ** 2
        if between_var > current_max:
            current_max = between_var
            threshold = i
    return threshold

def extract_pcd_features_from_pil(pil_img, pipeline):
    from skimage.feature import graycomatrix, graycoprops
    from skimage.measure import label, regionprops

    rgb_arr = np.array(pil_img.convert("RGB"), dtype=np.uint8)
    hsv_arr = np.array(pil_img.convert("HSV"), dtype=np.uint8)
    gray_arr = np.array(pil_img.convert("L"), dtype=np.uint8)

    th = compute_otsu_threshold(gray_arr)
    mask = (gray_arr < th).astype(np.uint8) * 255
    if np.sum(mask > 0) < 50:
        mask = np.ones_like(gray_arr, dtype=np.uint8) * 255

    fg_mask = mask > 0
    obj_ratio = float(np.sum(fg_mask) / mask.size)
    data = {}

    channels = [
        ('RGB_C1', rgb_arr[:, :, 0]), ('RGB_C2', rgb_arr[:, :, 1]), ('RGB_C3', rgb_arr[:, :, 2]),
        ('HSV_C1', hsv_arr[:, :, 0]), ('HSV_C2', hsv_arr[:, :, 1]), ('HSV_C3', hsv_arr[:, :, 2])
    ]

    for name, ch in channels:
        fg_vals = ch[fg_mask] if np.sum(fg_mask) > 0 else ch.flatten()
        prefix = 'R' if name == 'RGB_C1' else 'G' if name == 'RGB_C2' else 'B' if name == 'RGB_C3' else 'H' if name == 'HSV_C1' else 'S' if name == 'HSV_C2' else 'V'
        data[f"{prefix}_mean"] = float(np.mean(fg_vals))
        data[f"{prefix}_std"] = float(np.std(fg_vals))
        data[f"{prefix}_median"] = float(np.median(fg_vals))

        hist, _ = np.histogram(fg_vals, bins=16, range=(0, 256), density=True)
        for i, val in enumerate(hist):
            data[f"{name}_hist_{i}"] = float(val)

    data["object_pixel_ratio"] = obj_ratio

    masked_gray = np.where(mask > 0, gray_arr, 0).astype(np.uint8)
    distances = [1]
    angles = [0, np.pi/4, np.pi/2, 3*np.pi/4]
    glcm = graycomatrix(masked_gray, distances=distances, angles=angles, levels=256, symmetric=True, normed=True)

    angle_names = ['0', '45', '90', '135']
    props = ['contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation']

    for prop in props:
        vals = graycoprops(glcm, prop)[0]
        for idx, ang in enumerate(angle_names):
            data[f"GLCM_{prop}_{ang}"] = float(vals[idx])

    labeled_mask = label(fg_mask)
    regions = regionprops(labeled_mask)
    if regions:
        largest = max(regions, key=lambda r: r.area)
        area = float(largest.area)
        perimeter = float(largest.perimeter)
        circularity = float((4.0 * np.pi * area) / (perimeter ** 2)) if perimeter > 0 else 0.0
        eccentricity = float(largest.eccentricity)
        solidity = float(largest.solidity)
        major_len = float(getattr(largest, "axis_major_length", getattr(largest, "major_axis_length", 0.0)))
        minor_len = float(getattr(largest, "axis_minor_length", getattr(largest, "minor_axis_length", 0.0)))
        aspect_ratio = float(major_len / minor_len) if minor_len > 0 else 1.0
    else:
        area, perimeter, circularity, eccentricity, solidity, aspect_ratio = 0.0, 0.0, 0.0, 0.0, 0.0, 1.0

    data["shape_area"] = area
    data["shape_perimeter"] = perimeter
    data["shape_circularity"] = circularity
    data["shape_eccentricity"] = eccentricity
    data["shape_solidity"] = solidity
    data["shape_aspect_ratio"] = aspect_ratio

    expected_cols = getattr(pipeline, "feature_names_in_", None)
    if expected_cols is not None:
        return np.array([[data.get(col, 0.0) for col in expected_cols]], dtype=np.float64)
    else:
        return np.array([list(data.values())], dtype=np.float64)

def normalize_label(raw_label):
    lbl = str(raw_label).lower().strip()
    if "half" in lbl or "setengah" in lbl:
        return "half_ripe"
    elif "unripe" in lbl or "mentah" in lbl:
        return "unripe"
    elif "ripe" in lbl or "matang" in lbl:
        return "ripe"
    return "ripe"

# --- Section: Health Check Endpoints ---
@app.route("/", methods=["GET"])
@app.route("/health", methods=["GET"])
@app.route("/api", methods=["GET"])
@app.route("/api/index", methods=["GET"])
@app.route("/api/index.py", methods=["GET"])
def health_check():
    return jsonify({
        "status": "online",
        "service": "Banana Classifier API (Serverless TFLite)",
        "models": {
            "pcd_ml": model_pcd_ml is not None,
            "raw_mobilenet": interp_raw is not None,
            "pcd_mobilenet": interp_mixed is not None
        },
        "errors": load_errors
    })

# --- Section: Models Status Endpoint ---
@app.route("/api/models", methods=["GET"])
@app.route("/models", methods=["GET"])
def get_models_status():
    def get_info(filepath, is_loaded):
        if filepath and os.path.exists(filepath):
            stats = os.stat(filepath)
            return {
                "installed": is_loaded,
                "filename": os.path.basename(filepath),
                "sizeMb": f"{stats.st_size / (1024*1024):.2f}"
            }
        return {"installed": False, "filename": os.path.basename(filepath) if filepath else None, "sizeMb": None}

    return jsonify({
        "status": "success",
        "models": {
            "pcd_ml": get_info(JOBLIB_MODEL_PATH, model_pcd_ml is not None),
            "raw_mobilenet": get_info(TFLITE_RAW_PATH, interp_raw is not None),
            "pcd_mobilenet": get_info(TFLITE_MIXED_PATH, interp_mixed is not None)
        },
        "errors": load_errors
    })

# --- Section: Prediction Endpoint ---
@app.route("/", methods=["POST"])
@app.route("/predict", methods=["POST"])
@app.route("/api/classify", methods=["POST"])
@app.route("/api/predict", methods=["POST"])
@app.route("/api/index", methods=["POST"])
@app.route("/api/index.py", methods=["POST"])
def predict():
    file = request.files.get("file") or request.files.get("image")
    if not file or file.filename == "":
        return jsonify({"error": "No image file provided"}), 400

    try:
        image_bytes = file.read()
        pil_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")

        results = {
            "status": "success",
            "experiments": {}
        }

        # 1. PCD + ML
        if model_pcd_ml is not None:
            try:
                features_input = extract_pcd_features_from_pil(pil_img, model_pcd_ml)
                clf = model_pcd_ml.named_steps.get("classifier", model_pcd_ml) if hasattr(model_pcd_ml, "named_steps") else model_pcd_ml

                if hasattr(model_pcd_ml, "named_steps"):
                    imp = model_pcd_ml.named_steps.get("imputer")
                    if imp and not hasattr(imp, "_fill_dtype"):
                        imp._fill_dtype = np.float64

                try:
                    pred = model_pcd_ml.predict(features_input)[0]
                except Exception:
                    pred = clf.predict(features_input)[0]

                conf = 95.0
                try:
                    probas = model_pcd_ml.predict_proba(features_input)[0]
                    conf = float(np.max(probas)) * 100
                except Exception:
                    try:
                        probas = clf.predict_proba(features_input)[0]
                        conf = float(np.max(probas)) * 100
                    except Exception:
                        pass

                results["experiments"]["pcd_ml"] = {
                    "name": "PCD + ML",
                    "method": "Ekstraksi Fitur Citra (Otsu, Warna, GLCM) + Random Forest",
                    "prediction": normalize_label(pred),
                    "confidence": round(conf, 1),
                    "available": True,
                    "model_file": os.path.basename(JOBLIB_MODEL_PATH)
                }
            except Exception as e:
                results["experiments"]["pcd_ml"] = {
                    "name": "PCD + ML",
                    "error": f"Gagal mengekstraksi/inferensi: {str(e)}",
                    "available": False
                }
        else:
            err_msg = load_errors.get("pcd_ml", "Model file not found")
            results["experiments"]["pcd_ml"] = {
                "name": "PCD + ML",
                "available": False,
                "note": f"Model PCD+ML tidak aktif: {err_msg}"
            }

        # 2. Raw + MobileNetV2 (TFLite)
        if interp_raw is not None:
            try:
                resized_raw = pil_img.resize((224, 224), Image.Resampling.BILINEAR)
                raw_arr = np.array(resized_raw, dtype=np.float32)
                raw_proc = (raw_arr / 127.5) - 1.0
                raw_proc = np.expand_dims(raw_proc, axis=0)

                input_details = interp_raw.get_input_details()
                output_details = interp_raw.get_output_details()
                interp_raw.set_tensor(input_details[0]["index"], raw_proc)
                interp_raw.invoke()
                preds = interp_raw.get_tensor(output_details[0]["index"])[0]

                top_idx = int(np.argmax(preds))
                conf = float(preds[top_idx])
                pred_label = CLASS_NAMES[top_idx] if top_idx < len(CLASS_NAMES) else f"class_{top_idx}"

                results["experiments"]["raw_mobilenet"] = {
                    "name": "Raw + MobileNetV2",
                    "method": "Deep Learning (Tanpa Pra-proses Segmentasi)",
                    "prediction": normalize_label(pred_label),
                    "confidence": round(conf * 100, 1),
                    "available": True,
                    "model_file": os.path.basename(TFLITE_RAW_PATH)
                }
            except Exception as e:
                results["experiments"]["raw_mobilenet"] = {"name": "Raw + MobileNetV2", "error": str(e), "available": False}
        else:
            err_msg = load_errors.get("raw_mobilenet", "Model file not found")
            results["experiments"]["raw_mobilenet"] = {"name": "Raw + MobileNetV2", "available": False, "note": err_msg}

        # 3. PCD + MobileNetV2 (TFLite with Otsu)
        if interp_mixed is not None:
            try:
                gray_arr = np.array(pil_img.convert("L"), dtype=np.uint8)
                th = compute_otsu_threshold(gray_arr)
                mask = (gray_arr < th).astype(np.uint8) * 255
                if np.sum(mask > 0) < 50:
                    mask = np.ones_like(gray_arr, dtype=np.uint8) * 255

                rgb_arr = np.array(pil_img.convert("RGB"), dtype=np.uint8)
                segmented_rgb = np.where(mask[:, :, None] > 0, rgb_arr, 0).astype(np.uint8)

                seg_img = Image.fromarray(segmented_rgb).resize((224, 224), Image.Resampling.BILINEAR)
                seg_arr = np.array(seg_img, dtype=np.float32)
                seg_proc = (seg_arr / 127.5) - 1.0
                seg_proc = np.expand_dims(seg_proc, axis=0)

                in_det = interp_mixed.get_input_details()
                out_det = interp_mixed.get_output_details()
                interp_mixed.set_tensor(in_det[0]["index"], seg_proc)
                interp_mixed.invoke()
                preds = interp_mixed.get_tensor(out_det[0]["index"])[0]

                top_i = int(np.argmax(preds))
                conf = float(preds[top_i])
                pred_lbl = CLASS_NAMES[top_i] if top_i < len(CLASS_NAMES) else f"class_{top_i}"

                results["experiments"]["pcd_mobilenet"] = {
                    "name": "PCD + MobileNetV2",
                    "method": "Segmentasi Otsu + MobileNetV2",
                    "prediction": normalize_label(pred_lbl),
                    "confidence": round(conf * 100, 1),
                    "available": True,
                    "model_file": os.path.basename(TFLITE_MIXED_PATH)
                }
            except Exception as e:
                results["experiments"]["pcd_mobilenet"] = {"name": "PCD + MobileNetV2", "error": str(e), "available": False}
        else:
            err_msg = load_errors.get("pcd_mobilenet", "Model file not found")
            results["experiments"]["pcd_mobilenet"] = {"name": "PCD + MobileNetV2", "available": False, "note": err_msg}

        # Final consensus
        primary = results["experiments"].get("raw_mobilenet") or results["experiments"].get("pcd_ml") or results["experiments"].get("pcd_mobilenet")
        if primary and primary.get("prediction"):
            results["prediction"] = primary["prediction"]
            results["confidence"] = primary["confidence"]
        else:
            results["prediction"] = "ripe"
            results["confidence"] = 95.0

        return jsonify(results)

    except Exception as e:
        return jsonify({"error": str(e)}), 500

# --- Section: Server Entry Point ---
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)

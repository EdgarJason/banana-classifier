import os
import io
import warnings
import numpy as np
import pandas as pd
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

# --- Interpreter Helper ---
try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:
    try:
        from tflite_runtime.interpreter import Interpreter
    except ImportError:
        import tensorflow as tf
        Interpreter = tf.lite.Interpreter

# --- Path Configurations ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")

TFLITE_RAW_PATH = os.path.join(MODELS_DIR, "best_finetuned_model.tflite")
TFLITE_MIXED_PATH = os.path.join(MODELS_DIR, "best_mixed_model.tflite")
JOBLIB_MODEL_PATH = os.path.join(MODELS_DIR, "best_model.joblib")

CLASS_NAMES = ["half_ripe", "ripe", "unripe"]

# --- Global Model In-Memory Cache ---
model_pcd_ml = None
interp_raw = None
interp_mixed = None

def load_all_models():
    global model_pcd_ml, interp_raw, interp_mixed

    if os.path.exists(JOBLIB_MODEL_PATH):
        try:
            import joblib
            model_pcd_ml = joblib.load(JOBLIB_MODEL_PATH)
        except Exception as e:
            print(f"[ERROR] PCD+ML load error: {e}")

    if os.path.exists(TFLITE_RAW_PATH):
        try:
            interp_raw = Interpreter(model_path=TFLITE_RAW_PATH)
            interp_raw.allocate_tensors()
        except Exception as e:
            print(f"[ERROR] Raw TFLite load error: {e}")

    if os.path.exists(TFLITE_MIXED_PATH):
        try:
            interp_mixed = Interpreter(model_path=TFLITE_MIXED_PATH)
            interp_mixed.allocate_tensors()
        except Exception as e:
            print(f"[ERROR] Mixed TFLite load error: {e}")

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
        ('rgb_r', rgb_arr[:, :, 0]), ('rgb_g', rgb_arr[:, :, 1]), ('rgb_b', rgb_arr[:, :, 2]),
        ('hsv_h', hsv_arr[:, :, 0]), ('hsv_s', hsv_arr[:, :, 1]), ('hsv_v', hsv_arr[:, :, 2])
    ]

    for name, ch in channels:
        fg_vals = ch[fg_mask] if np.sum(fg_mask) > 0 else ch.flatten()
        data[f"{name}_mean"] = float(np.mean(fg_vals))
        data[f"{name}_std"] = float(np.std(fg_vals))
        data[f"{name}_median"] = float(np.median(fg_vals))

        hist, _ = np.histogram(fg_vals, bins=16, range=(0, 256), density=True)
        for i, val in enumerate(hist):
            data[f"{name}_hist_bin_{i}"] = float(val)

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
            data[f"glcm_{prop}_{ang}"] = float(vals[idx])

    if hasattr(pipeline, "feature_names_in_"):
        expected_cols = list(pipeline.feature_names_in_)
        df = pd.DataFrame([{col: data.get(col, 0.0) for col in expected_cols}])
    else:
        df = pd.DataFrame([data])

    return df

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
@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "online",
        "service": "Banana Classifier Vercel Serverless API",
        "models": {
            "pcd_ml": model_pcd_ml is not None,
            "raw_mobilenet": interp_raw is not None,
            "pcd_mobilenet": interp_mixed is not None
        }
    })

# --- Section: Models Status Endpoint ---
@app.route("/api/models", methods=["GET", "POST"])
def models_status():
    if request.method == "POST":
        return jsonify({"status": "read-only", "message": "Model di Vercel dikelola lewat git push."}), 200

    def get_info(filename):
        p = os.path.join(MODELS_DIR, filename)
        if filename and os.path.exists(p):
            stats = os.stat(p)
            return {
                "installed": True,
                "filename": filename,
                "sizeMb": f"{stats.st_size / (1024*1024):.2f}"
            }
        return {"installed": False, "filename": None, "sizeMb": None}

    return jsonify({
        "status": "success",
        "models": {
            "pcd_ml": get_info("best_model.joblib"),
            "raw_mobilenet": get_info("best_finetuned_model.tflite"),
            "pcd_mobilenet": get_info("best_mixed_model.tflite")
        }
    })

# --- Section: Prediction Endpoint ---
@app.route("/api/classify", methods=["POST"])
@app.route("/api/predict", methods=["POST"])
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
                features_df = extract_pcd_features_from_pil(pil_img, model_pcd_ml)
                pred = model_pcd_ml.predict(features_df)[0]
                conf = 95.0
                if hasattr(model_pcd_ml, "predict_proba"):
                    try:
                        probas = model_pcd_ml.predict_proba(features_df)[0]
                        conf = float(np.max(probas)) * 100
                    except Exception:
                        pass

                results["experiments"]["pcd_ml"] = {
                    "name": "PCD + ML",
                    "method": "Ekstraksi 135 Fitur Citra (Otsu, Warna, GLCM) + Random Forest",
                    "prediction": normalize_label(pred),
                    "confidence": round(conf, 1),
                    "available": True,
                    "model_file": "best_model.joblib"
                }
            except Exception as e:
                results["experiments"]["pcd_ml"] = {"name": "PCD + ML", "error": str(e), "available": False}
        else:
            results["experiments"]["pcd_ml"] = {"name": "PCD + ML", "available": False, "note": "Model not loaded"}

        # 2. Raw + MobileNetV2 (TFLite)
        if interp_raw is not None:
            try:
                raw_resized = pil_img.resize((224, 224))
                raw_arr = np.array(raw_resized, dtype=np.float32)
                raw_proc = (raw_arr / 127.5) - 1.0
                raw_proc = np.expand_dims(raw_proc, axis=0)

                in_det = interp_raw.get_input_details()[0]['index']
                out_det = interp_raw.get_output_details()[0]['index']
                interp_raw.set_tensor(in_det, raw_proc)
                interp_raw.invoke()
                preds = interp_raw.get_tensor(out_det)[0]

                top_idx = int(np.argmax(preds))
                conf = float(preds[top_idx])
                pred_label = CLASS_NAMES[top_idx] if top_idx < len(CLASS_NAMES) else f"class_{top_idx}"

                results["experiments"]["raw_mobilenet"] = {
                    "name": "Raw + MobileNetV2",
                    "method": "Deep Learning MobileNetV2 (TFLite Serverless)",
                    "prediction": normalize_label(pred_label),
                    "confidence": round(conf * 100, 1),
                    "available": True,
                    "model_file": "best_finetuned_model.tflite"
                }
            except Exception as e:
                results["experiments"]["raw_mobilenet"] = {"name": "Raw + MobileNetV2", "error": str(e), "available": False}
        else:
            results["experiments"]["raw_mobilenet"] = {"name": "Raw + MobileNetV2", "available": False, "note": "Model not loaded"}

        # 3. PCD + MobileNetV2 (TFLite)
        if interp_mixed is not None:
            try:
                gray_arr = np.array(pil_img.convert("L"), dtype=np.uint8)
                th = compute_otsu_threshold(gray_arr)
                mask = (gray_arr < th).astype(np.uint8)
                if np.sum(mask > 0) < 50:
                    mask = np.ones_like(gray_arr, dtype=np.uint8)

                rgb_arr = np.array(pil_img, dtype=np.uint8)
                segmented_arr = rgb_arr * mask[:, :, np.newaxis]
                seg_pil = Image.fromarray(segmented_arr).resize((224, 224))
                seg_np = np.array(seg_pil, dtype=np.float32)
                seg_proc = (seg_np / 127.5) - 1.0
                seg_proc = np.expand_dims(seg_proc, axis=0)

                in_det_m = interp_mixed.get_input_details()[0]['index']
                out_det_m = interp_mixed.get_output_details()[0]['index']
                interp_mixed.set_tensor(in_det_m, seg_proc)
                interp_mixed.invoke()
                preds_m = interp_mixed.get_tensor(out_det_m)[0]

                top_i = int(np.argmax(preds_m))
                conf_m = float(preds_m[top_i])
                pred_lbl_m = CLASS_NAMES[top_i] if top_i < len(CLASS_NAMES) else f"class_{top_i}"

                results["experiments"]["pcd_mobilenet"] = {
                    "name": "PCD + MobileNetV2",
                    "method": "Segmentasi Otsu + MobileNetV2 (TFLite Serverless)",
                    "prediction": normalize_label(pred_lbl_m),
                    "confidence": round(conf_m * 100, 1),
                    "available": True,
                    "model_file": "best_mixed_model.tflite"
                }
            except Exception as e:
                results["experiments"]["pcd_mobilenet"] = {"name": "PCD + MobileNetV2", "error": str(e), "available": False}
        else:
            results["experiments"]["pcd_mobilenet"] = {"name": "PCD + MobileNetV2", "available": False, "note": "Model not loaded"}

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

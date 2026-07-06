"""
app.py
Aplikasi Web Flask - Klasifikasi Jenis Bunga
menggunakan model Transfer Learning Xception yang sudah dilatih.
"""

import os
import numpy as np
from flask import Flask, request, render_template, url_for
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from werkzeug.utils import secure_filename

app = Flask(__name__)

UPLOAD_FOLDER = os.path.join("static", "uploads")
ALLOWED_EXT = {"png", "jpg", "jpeg"}
IMG_SIZE = (299, 299)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

from huggingface_hub import hf_hub_download

HF_REPO_ID = "warpsyy/flower-xception"

print("Mengunduh model dari Hugging Face (jika belum ada cache)...")
MODEL_PATH = hf_hub_download(repo_id=HF_REPO_ID, filename="flower_xception_final.h5")
LABELS_PATH = hf_hub_download(repo_id=HF_REPO_ID, filename="labels.txt")

print("Memuat model, mohon tunggu...")
model = load_model(MODEL_PATH)

with open(LABELS_PATH) as f:
    class_names = [line.strip() for line in f.readlines()]

print("Model berhasil dimuat. Kelas:", class_names)


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT


def predict_image(img_path):
    img = image.load_img(img_path, target_size=IMG_SIZE)
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    preds = model.predict(img_array)[0]
    top_idx = int(np.argmax(preds))
    confidence = float(preds[top_idx]) * 100

    top3_idx = preds.argsort()[-3:][::-1]
    top3 = [(class_names[i], float(preds[i]) * 100) for i in top3_idx]

    return class_names[top_idx], confidence, top3


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        if "file" not in request.files:
            return render_template("index.html", error="Tidak ada file yang diunggah.")

        file = request.files["file"]

        if file.filename == "":
            return render_template("index.html", error="Silakan pilih file gambar terlebih dahulu.")

        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
            file.save(filepath)

            label, confidence, top3 = predict_image(filepath)

            return render_template(
                "index.html",
                image_path=url_for("static", filename=f"uploads/{filename}"),
                label=label,
                confidence=round(confidence, 2),
                top3=top3,
            )
        else:
            return render_template("index.html", error="Format file tidak didukung. Gunakan PNG/JPG/JPEG.")

    return render_template("index.html")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=True)
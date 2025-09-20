from flask import Flask, render_template, request, redirect, url_for, send_from_directory
import os
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from werkzeug.utils import secure_filename
import joblib

# ------------------ FLASK SETUP ------------------
app = Flask(__name__)
app.secret_key = "supersecretkey"
UPLOAD_FOLDER = "uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ------------------ MODEL FILES ------------------
MODEL_FILE = "toxic_model.pkl"
VECTORIZER_FILE = "vectorizer.pkl"
KAGGLE_CSV_PATH = "datasets/train.csv"  # path to Kaggle CSV

# ------------------ LOAD OR TRAIN MODEL ------------------
if os.path.exists(MODEL_FILE) and os.path.exists(VECTORIZER_FILE):
    model = joblib.load(MODEL_FILE)
    vectorizer = joblib.load(VECTORIZER_FILE)
else:
    # Load Kaggle dataset
    if os.path.exists(KAGGLE_CSV_PATH):
        df = pd.read_csv(KAGGLE_CSV_PATH)
        # Ensure necessary columns exist
        if "comment_text" not in df.columns or "toxic" not in df.columns:
            raise ValueError("Dataset must have 'comment_text' and 'toxic' columns")
        df = df[["comment_text", "toxic"]].dropna()
    else:
        # Fallback small dataset
        df = pd.DataFrame({
            "comment_text": [
                "Hello, how are you?",
                "You are a stupid woman",
                "I love women empowerment",
                "madarchod",
                "She is very kind",
            ],
            "toxic": [0, 1, 0, 1, 0]
        })

    # Vectorize text
    vectorizer = TfidfVectorizer(max_features=30000, stop_words="english", ngram_range=(1,2))
    X = vectorizer.fit_transform(df["comment_text"].astype(str))
    y = df["toxic"]

    # Train model
    model = LogisticRegression(max_iter=2000)
    model.fit(X, y)

    # Save for future use
    joblib.dump(model, MODEL_FILE)
    joblib.dump(vectorizer, VECTORIZER_FILE)

# ------------------ TOXIC DETECTION ------------------
def detect_toxic(comment: str) -> int:
    vec = vectorizer.transform([comment])
    return int(model.predict(vec)[0])

# ------------------ FILE FILTER ------------------
BAD_KEYWORDS = ["nude", "xxx", "nsfw", "violent", "porn", "abuse"]
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "gif", "pdf", "txt", "docx"}

def detect_bad_file(filename):
    return any(bad in filename.lower() for bad in BAD_KEYWORDS)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# ------------------ USERS + INBOX ------------------
users = {"u1": "User 1", "u2": "User 2"}
inbox = {"u1": [], "u2": []}

# ------------------ ROUTES ------------------
@app.route("/", methods=["GET", "POST"])
def home():
    if request.method == "POST":
        sender = request.form.get("sender")
        receiver = "u2" if sender == "u1" else "u1"

        # Text comment
        comment = request.form.get("comment", "").strip()
        if comment:
            if detect_toxic(comment) == 0:
                inbox[receiver].append(f"{users[sender]}: {comment}")
            else:
                inbox[sender].append("⚠️ Toxic comment blocked!")

        # File upload
        file = request.files.get("file")
        if file and file.filename:
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)

            if detect_bad_file(filename) or not allowed_file(filename):
                inbox[sender].append("⚠️ File blocked (unsafe or unsupported type)")
            else:
                file.save(filepath)
                if filename.lower().endswith(("png","jpg","jpeg","gif")):
                    inbox[receiver].append(
                        f'{users[sender]} sent an image:<br><img src="/uploads/{filename}" width="200">'
                    )
                else:
                    inbox[receiver].append(
                        f'{users[sender]} sent a file: <a href="/uploads/{filename}" target="_blank">{filename}</a>'
                    )

        return redirect(url_for("home"))

    return render_template("index.html", users=users, inbox=inbox)

# Serve uploaded files
@app.route("/uploads/<filename>")
def uploaded_file(filename):
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)

# ------------------ RUN APP ------------------
if __name__ == "__main__":
    app.run(debug=True)

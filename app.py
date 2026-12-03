from flask import Flask, request, render_template
from nlp import classify_email

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    email = ""

    if request.method == "POST":
        email = request.form.get("email", "").strip()

        if email:
            result = classify_email(email)

    return render_template(
        "index.html",
        result=result,
        email=email
    )

if __name__ == "__main__":
    app.run(debug=True)
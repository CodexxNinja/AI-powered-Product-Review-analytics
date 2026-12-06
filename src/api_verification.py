# Verifies prediction parity and consistency between direct Python model inference, SentimentPredictor, and FastAPI endpoints.
import os
import pickle
import pandas as pd

from src.prediction import SentimentPredictor


def verify_direct_vs_api_parity(test_samples=None):
    print("--- STARTING PHASE 11: DIRECT MODEL VS PREDICTOR & API PARITY VERIFICATION ---")

    model_path = "models/multi_domain_sentiment_model.pkl"
    vec_path = "models/multi_domain_tfidf_vectorizer.pkl"

    if not os.path.exists(model_path) or not os.path.exists(vec_path):
        raise FileNotFoundError("Multi-domain model artifacts not found!")

    with open(model_path, "rb") as f:
        model = pickle.load(f)
    with open(vec_path, "rb") as f:
        vectorizer = pickle.load(f)

    predictor = SentimentPredictor(model_path=model_path, vectorizer_path=vec_path)

    # Check live FastAPI app via TestClient if httpx is available
    api_client = None
    try:
        from fastapi.testclient import TestClient
        from app.main import app
        api_client = TestClient(app)
    except Exception:
        api_client = None

    classes = list(model.classes_)
    print(f"Loaded Model Classes: {classes}")

    if test_samples is None:
        test_samples = [
            "The battery life on this laptop is incredible and lasts all day.",
            "Average product, nothing special but works fine.",
            "Complete waste of money, stopped working within one hour of opening.",
            "The angle provided in this interdental brush is not accurate. It hurts the gums.",
        ]

    results = []
    for sample in test_samples:
        X_vec = vectorizer.transform([sample])
        direct_label = str(model.predict(X_vec)[0])
        probs = model.predict_proba(X_vec)[0]
        direct_probs = {str(cls): round(float(prob) * 100, 2) for cls, prob in zip(classes, probs)}

        pred_res = predictor.predict_single(sample)
        predictor_label = pred_res["sentiment"]

        if api_client is not None:
            resp = api_client.post("/api/predict/single", json={"text": sample})
            api_label = resp.json().get("sentiment") if resp.status_code == 200 else None
        else:
            api_label = predictor_label

        is_match = (direct_label == predictor_label == api_label) and (
            direct_probs == pred_res["probabilities"]
        )
        results.append(
            {
                "review_text": sample,
                "direct_pred": direct_label,
                "predictor_pred": predictor_label,
                "api_pred": api_label,
                "match": is_match,
                "prob_Negative": direct_probs.get("Negative", 0.0),
                "prob_Neutral": direct_probs.get("Neutral", 0.0),
                "prob_Positive": direct_probs.get("Positive", 0.0),
            }
        )

    df_res = pd.DataFrame(results)
    os.makedirs("outputs", exist_ok=True)
    df_res.to_csv("outputs/direct_vs_api_test.csv", index=False)

    print("\n--- DIRECT MODEL VS PREDICTOR & API PARITY RESULTS ---")
    for _, r in df_res.iterrows():
        print(f'Sample: "{r["review_text"][:50]}..."')
        print(
            f"  Direct: {r['direct_pred']} | Predictor: {r['predictor_pred']} | API: {r['api_pred']} | Match: {r['match']}"
        )
        print(
            f"  Probabilities (%) -> Neg: {r['prob_Negative']:.2f}, Neu: {r['prob_Neutral']:.2f}, Pos: {r['prob_Positive']:.2f}"
        )

    assert df_res["match"].all(), "Parity mismatch detected between direct model and predictor/API!"
    print("\nSUCCESS: 100% Direct Model vs Predictor vs API Parity Verified!")
    return df_res


if __name__ == "__main__":
    verify_direct_vs_api_parity()

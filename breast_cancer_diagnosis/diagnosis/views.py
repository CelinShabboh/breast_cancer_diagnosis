import joblib
import numpy as np
import json
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt

model = joblib.load("diagnosis/ml_model/cancer_detection.pkl")
scaler = joblib.load("diagnosis/ml_model/scaler.pkl")  

feature_names = [
    "mean radius", "mean texture", "mean perimeter", "mean area", "mean smoothness",
    "mean compactness", "mean concavity", "mean concave points", "mean symmetry", "mean fractal dimension",
    "radius error", "texture error", "perimeter error", "area error", "smoothness error",
    "compactness error", "concavity error", "concave points error", "symmetry error", "fractal dimension error",
    "worst radius", "worst texture", "worst perimeter", "worst area", "worst smoothness",
    "worst compactness", "worst concavity", "worst concave points", "worst symmetry", "worst fractal dimension"
]

@csrf_exempt
def predict_cancer(request):
    if request.method == "POST":
        try:
            data = json.loads(request.body)
            input_features = data.get("features", [])

            if len(input_features) != 30:
                return JsonResponse({"error": "عدد الميزات يجب أن يكون 30"}, status=400)

            input_array = np.array([input_features])

            input_array_scaled = scaler.transform(input_array)

            prediction = model.predict(input_array_scaled)[0]
            
            probabilities = model.predict_proba(input_array_scaled)[0]
            confidence = max(probabilities)  

            return JsonResponse({
                "prediction": "خبيث" if prediction == 1 else "حميد",
                "confidence_score": round(confidence * 100, 2)  
            })

        except Exception as e:
            return JsonResponse({"error": str(e)}, status=500)

    return JsonResponse({"error": "يجب استخدام طلب POST"}, status=400)

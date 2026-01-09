from django.urls import path
from .views import predict_cancer

urlpatterns = [
    path("predict-cancer/", predict_cancer, name="predict_cancer"),
]
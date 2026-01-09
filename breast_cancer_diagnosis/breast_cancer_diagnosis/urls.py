from django.urls import path, include

urlpatterns = [
    path("diagnosis/", include("diagnosis.urls")), 
]

from django.urls import path
from .views import crop_recommendation, fertilizer_recommendation, yield_prediction, disease_detection

urlpatterns = [
    path('', crop_recommendation, name='crop'),
    path('fertilizer/', fertilizer_recommendation, name='fertilizer'),
    path('yield/', yield_prediction, name='yield'),
    path('disease/', disease_detection, name='disease'),
]
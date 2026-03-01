from django import forms

class CropForm(forms.Form):
    nitrogen = forms.FloatField()
    phosphorus = forms.FloatField()
    potassium = forms.FloatField()
    temperature = forms.FloatField()
    humidity = forms.FloatField()
    ph = forms.FloatField()
    rainfall = forms.FloatField()

class FertilizerForm(forms.Form):
    Soil_Type = forms.CharField()
    Soil_pH = forms.FloatField()
    Soil_Moisture = forms.FloatField()
    Organic_Carbon = forms.FloatField()
    Electrical_Conductivity = forms.FloatField()
    Nitrogen_Level = forms.FloatField()
    Phosphorus_Level = forms.FloatField()
    Potassium_Level = forms.FloatField()
    Temperature = forms.FloatField()
    Humidity = forms.FloatField()
    Rainfall = forms.FloatField()
    Crop_Type = forms.CharField()
    Crop_Growth_Stage = forms.CharField()
    Season = forms.CharField()
    Irrigation_Type = forms.CharField()
    Previous_Crop = forms.CharField()
    Region = forms.CharField()
    Fertilizer_Used_Last_Season = forms.FloatField()
    Yield_Last_Season = forms.FloatField()

class YieldForm(forms.Form):
    Crop = forms.CharField()
    Soil_Type = forms.CharField()
    Season = forms.CharField()
    Irrigation_Type = forms.CharField()
    Area = forms.FloatField()
    Rainfall = forms.FloatField()
    Temperature = forms.FloatField()
    Fertilizer_Used = forms.FloatField()
    Humidity = forms.FloatField()

class DiseaseForm(forms.Form):
    image = forms.ImageField()
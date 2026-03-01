from django.shortcuts import render
from .forms import CropForm, FertilizerForm, YieldForm, DiseaseForm
from .predict import predict_crop
from .fertilizer_predict import predict_fertilizer
from .disease_predict import predict_disease
from django.core.files.storage import FileSystemStorage
# Create your views here.
def crop_recommendation(request):
    result = None

    if request.method == "POST":
        form = CropForm(request.POST)
        if form.is_valid():
            data = [
                form.cleaned_data['nitrogen'],
                form.cleaned_data['phosphorus'],
                form.cleaned_data['potassium'],
                form.cleaned_data['temperature'],
                form.cleaned_data['humidity'],
                form.cleaned_data['ph'],
                form.cleaned_data['rainfall'],
            ]
            result = predict_crop(data)
    else:
        form = CropForm()

    return render(request, "crop.html", {"form": form, "result": result})

def fertilizer_recommendation(request):
    result = None

    if request.method == "POST":
        form = FertilizerForm(request.POST)
        if form.is_valid():
            data = form.cleaned_data
            result = predict_fertilizer(data)
    else:
        form = FertilizerForm()

    return render(request, "fertilizer.html", {"form": form, "result": result})


from .yield_predict import predict_yield
from .forms import YieldForm

def yield_prediction(request):
    result = None

    if request.method == "POST":
        form = YieldForm(request.POST)
        if form.is_valid():
            data = form.cleaned_data
            result = predict_yield(data)
    else:
        form = YieldForm()

    return render(request, "yield.html", {"form": form, "result": result})


def disease_detection(request):
    result = None
    uploaded_file_url = None

    if request.method == "POST":
        form = DiseaseForm(request.POST, request.FILES)
        if form.is_valid():
            image_file = form.cleaned_data['image']

            fs = FileSystemStorage()
            filename = fs.save(image_file.name, image_file)
            file_path = fs.path(filename)

            label, confidence = predict_disease(file_path)
            uploaded_file_url = fs.url(filename)

    else:
        form = DiseaseForm()

    return render(request, "disease.html", {
        "form": form,
        "result": label,
        "confidence": confidence,
        "uploaded_file_url": uploaded_file_url
    })


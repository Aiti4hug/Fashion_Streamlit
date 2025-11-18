import transforms
from fastapi import FastAPI, UploadFile, File, HTTPException
import io
import uvicorn
import torch
from torchvision import transforms
import torch.nn as nn
from PIL import Image
import streamlit as st
import os


class CheckImage(nn.Module):
    def __init__(self):
        super().__init__()

        self.first = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.second = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 14 * 14, 64),
            nn.ReLU(),
            nn.Linear(64, 10)
        )

    def forward(self, x):
        x = self.first(x)
        x = self.second(x)
        return x


transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((28, 28)),
    transforms.ToTensor()
])

check_image_app = FastAPI()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = CheckImage()
model.load_state_dict(torch.load('model_fashion.pth', map_location=device))
model.to(device)
model.eval()


st.title('FASHION CLASSIFIER MODEL')
st.text('LOAD image')

mnist_image = st.file_uploader('drop images', type=['png', 'jpg', 'jpeg'])

if mnist_image is not None:
    st.image(mnist_image, caption='loader')


if st.button('Determine the number'):
    try:
        if mnist_image is None:
            st.error("Please upload an image first!")
            st.stop()

        img = Image.open(mnist_image)
        img_tensor = transform(img).unsqueeze(0).to(device)

        with torch.no_grad():
            y_pred = model(img_tensor)
            pred = y_pred.argmax(dim=1).item()

        classes = [
            "T-shirt/top",
            "Trouser",
            "Pullover",
            "Dress",
            "Coat",
            "Sandal",
            "Shirt",
            "Sneaker",
            "Bag",
            "Ankle boot"
        ]

        st.success(f'Answer: {classes[pred]}')

    except Exception as e:
        st.exception(f'error {str(e)}')

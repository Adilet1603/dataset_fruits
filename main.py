from fastapi import HTTPException
from fastapi import FastAPI, UploadFile, File
import io
import uvicorn
import torch
from torchvision import transforms
import torch.nn as nn
from PIL import Image


classes = ['apple', 'banana', 'grape', 'watermelon', 'cherry']

transform_data = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor()
])




class FruitClassification(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, 5)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.global_pool(x)
        x = self.classifier(x)
        return x


fruits_app = FastAPI()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = FruitClassification()
model.load_state_dict(torch.load('model_fruits.pth', map_location=device))
model.eval()

@fruits_app.post('/predict')
async def check_image(file: UploadFile = File(...)):
    try:
        image_data = await file.read()

        if not image_data:
            raise HTTPException(status_code= 400, detail='File not found')

        img = Image.open(io.BytesIO(image_data))
        img_tensor = transform_data(img).unsqueeze(0).to(device)

        with torch.no_grad():
            y_pred = model(img_tensor)
            pred = y_pred.argmax(dim=1).item()

        return {'Answer': classes[pred]}
    except Exception as e:
        raise HTTPException(status_code=500, detail= str (e))

if __name__ == '__main__':
    uvicorn.run(fruits_app, host='127.0.0.5', port=8000)


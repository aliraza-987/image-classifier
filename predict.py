import torch
import torchvision.transforms as transforms
from PIL import Image
import sys
from model import CNN

classes = ['airplane', 'automobile', 'bird', 'cat', 'deer',
           'dog', 'frog', 'horse', 'ship', 'truck']

def predict(image_path):
    transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    image = Image.open(image_path).convert('RGB')
    image = transform(image).unsqueeze(0)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = CNN().to(device)
    model.load_state_dict(torch.load('cifar10_cnn.pth', map_location=device))
    model.eval()

    with torch.no_grad():
        output = model(image.to(device))
        _, predicted = torch.max(output, 1)
        print(f'Predicted class: {classes[predicted.item()]}')

if __name__ == '__main__':
    predict(sys.argv[1])
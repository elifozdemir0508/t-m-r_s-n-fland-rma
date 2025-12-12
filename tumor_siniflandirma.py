from matplotlib.lines import lineStyles
import kagglehub

# Download latest version
path = kagglehub.dataset_download("sartajbhuvaji/brain-tumor-classification-mri")

print("Path to dataset files:", path)
# kütüphaneler
import torch
import torch.nn as nn # katman
import torch.optim as optim # optimizasyon algoritması, weight değerleri belirleniyor
import torchvision  # gorüntü isleme
import torchvision.transforms as transforms # goruntu donusumleri
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
import cv2
import matplotlib.pyplot as plt
import numpy as np 
from PIL import Image


# cihazi belirleme 
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class CLAHETransform:
    def __call__(self, img):
        img_np = np.array(img)

        if len(img_np.shape) == 3:
            img_gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
        else:
            img_gray = img_np

        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        img_clahe = clahe.apply(img_gray)

        return Image.fromarray(img_clahe)


# veri seti yukleme 
def get_data_loaders(batch_size=64):
  transform = transforms.Compose([
      CLAHETransform(),
      transforms.Grayscale(num_output_channels = 1),
      transforms.Resize((64,64)),
      transforms.ToTensor(), # goruntuyu tensore cevirir, olceklendirme yapar
      transforms.Normalize((0.5,), (0.5,))
  ])

  # eğitim ve test verisini oluştur
  dataset = ImageFolder(root="/kaggle/input/brain-tumor-classification-mri/Training",transform=transform)


  test_dataset = ImageFolder(root="/kaggle/input/brain-tumor-classification-mri/Testing",transform=transform)



  # veri yukleyicisi
  train_loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
  test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle = True)
  return train_loader, test_loader


# visualize
def visualize_samples(loader,n):
  images, labels = next(iter(loader)) # ilk 5 den etiket ve goruntu bilgisi
  classes = loader.dataset.classes
  fig, axes = plt.subplots(1,n, figsize=(10,5)) # n farklı görüntü için görselleştirme
  for i in range(n):
    axes[i].imshow(images[i].squeeze(), cmap="gray") #gorseli gri tonlamalı göster
    axes[i].set_title(f"Label: {labels[i].item()}") # goruntuye ait etiketi baslik olarak yaz
    axes[i].axis("off") # eksenleri gizle

  plt.show()

# train_loader, test_loader = get_data_loaders(batch_size=8)
# visualize_samples(train_loader, 4)

# katman
class NeuralNetwork(nn.Module):
  def __init__(self): # nn bileşen tanımı
    super(NeuralNetwork,self).__init__()

    self.flatten = nn.Flatten() # gorüntüler vektör haline getiriyoruz
    self.fc1 = nn.Linear(64*64,512) # ilk bağlı
    self.relu = nn.ReLU() # parametreleri güncellemek için aktivaston kodu
    self.fc2 = nn.Linear(512,128)  # ikinci
    self.fc3 = nn.Linear(128,4) # cıkış 
    self.dropout = nn.Dropout(p=0.3)
    
    pass
  def forward(self,x): # ileri yayılım, giris x goruntu
    x = self.flatten(x) # vektor haline getir
    x = self.fc1(x) # 1.
    x = self.relu(x) # aktifasyon 
    x = self.dropout(x)
    x = self.fc2(x) # 2
    x = self.relu(x)
    x = self.dropout(x) 
    x = self.fc3(x)  # çıkış
    return x

# model 
model = NeuralNetwork().to(device) 
define_loss_and_optimizer = lambda model:(
    nn.CrossEntropyLoss(),
    optim.Adam(model.parameters(), lr=0.0001) # ağırlıklar
)

criterion, optimizer = define_loss_and_optimizer(model)

def train_model(model, train_loader, criterion, optimizer, epochs=20):
  model.train()
  train_losses = [] # epoch sonu loss değerlerini saklıyoruz
  for epoch in range(epochs):
    total_loss = 0 # toplam kayıp değeri
    for images,labels in train_loader: # verilerin üzerinden iterasyon
        images,labels = images.to(device), labels.to(device)    

        optimizer.zero_grad() # gradyanları sıfırla
        predictions = model(images) # model uygulama
        loss = criterion(predictions, labels) # tahmin ile gerçek arası loss değerleri hesaplama
        loss.backward() # geri yayılım 
        optimizer.step() #  ağırlıkları güncelle

        total_loss = total_loss + loss.item()

    avg_loss = total_loss / len(train_loader) # ortalama kayıp değer
    train_losses.append(avg_loss)

    print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.3f}")

      # loss grafiği
  plt.figure()
  plt.plot(range(1, epochs+1), train_losses, marker="o", linestyle="-", label="Train Loss")
  plt.xlabel("Epochs")
  plt.ylabel("Train Loss")
  plt.legend()
  plt.show()


# train_model(model, train_loader, criterion, optimizer, epochs=5)


def test_model(model, test_loader):
  model.eval()
  correct = 0
  total = 0

  with torch.no_grad(): # testte gradyan hesaplama gereksiz
    for images, labels in test_loader: # test verisini döngüye al
      images, labels = images.to(device), labels.to(device) # veriler cihaza
      predictions = model(images)
      _, predictions = torch.max(predictions, 1) # en yuksek etiketli sınıf etiketlerini al
      total += labels.size(0) # toplam verş sayisini güncelle
      correct += (predictions == labels).sum().item() # doğru tahminleri say
  print(f"Test Accuracy: {100*correct/total:.3f}%")



# test_model(model, test_loader)


# maiin

if __name__ == "__main__":
  train_loader, test_loader = get_data_loaders(batch_size=8) # veri yükleyicisini alıyoruz
  visualize_samples(train_loader, 4)
  model = NeuralNetwork().to(device)
  criterion, optimizer = define_loss_and_optimizer(model)
  train_model(model, train_loader, criterion, optimizer)
  test_model(model, test_loader)
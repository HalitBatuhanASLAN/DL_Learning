"""
Problem tanımı: mnist veri seti ile rakam sınıflandırma

ANN: Yapay sinir ağları
"""
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

# %% libraires

import torch # pytorch kütüphanesi, tensor işlemlerini gerçekleştirmek için kulanılır
import torch.nn as nn # yapay sinir ağı katmanlarını oluşturmak için
import torch.optim as optim # optimizasyon algortimalarını içerir
import torchvision # görüntü işleme ve predefined modeller içerir
import torchvision.transforms as transforms # görümtü dönüşümleri için
import matplotlib.pyplot as plt # görselleştirme

# optional: Kullandığımız cihazı belirlemek için
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# data loading(veri seti yükleme)

# batch_size -> verimizi kaçlı paketler halinde tanımlayacağımızı ifade eder, her iterasyondaki veri miktarı
def get_data_loaders(batch_size = 64):
    
    # compose ile birden fazla işlemi beraber yapıp sonucu elde ediyoruz
    transform = transforms.Compose([
        transforms.ToTensor(), # görüntüyü tensore çevirir ve scaling(ölçeklendirme) yapar 0-255 pixeli 0-1 arasına sıkıitırma
        transforms.Normalize((0.5,), (0.5,)) # pixel değerlerini -1 ile 1 arasına ölçekler
        ])

    # mnist indir ve train-test setlerini oluştur
    train_set = torchvision.datasets.MNIST(root="./data", train=True, download=True, transform= transform) # aynı klasörde data klasörünün içine koy
    test_set = torchvision.datasets.MNIST(root="./data", train=False, download=True, transform= transform)
    
    # pytorch veri yükleyicini oluşturma
    train_loader = torch.utils.data.DataLoader(train_set, batch_size= batch_size, shuffle= True) # veriyi bach boyutunda olacak şekilde karıştırarak yükle
    test_loader = torch.utils.data.DataLoader(test_set, batch_size= batch_size, shuffle=False)

    return train_loader, test_loader

#train_loader, test_loader = get_data_loaders()
# data visualization(veri görselleştirme)

def visualize_samples(loader, n):
    images, labels = next(iter(loader)) # ilk batchden görünüt ve label alacak
    fig, axes = plt.subplots(1,n,figsize=(10,5)) # n farklı görüntü için görselleştirme alanı
    for i in range(n):
        axes[i].imshow(images[i].squeeze(), cmap = "gray") # görseli gri tonlamalı olarak göster
        axes[i].set_title(f"label: {labels[i].item()}") # görünütye ait sınıf etiketini başlık olarak yaz
        axes[i].axis("off") # eksenleri gizle
    plt.show()

#visualize_samples(train_loader,4)
# %% model tanımlanması

# yapay sinir ağı sınıfı
class NeuralNetwork(nn.Module): # nnModuleden miras alacak
    def __init__(self): ## nn inşa etmek için gerekli olan bilesenleri tanımla
        super(NeuralNetwork,self).__init__()
        
        self.flatten = nn.Flatten() # elimizdeki görüntüleri vektör haline getireceği<
        
        # 28*28 bizim input size, 128 biz belirledik aynı fully connected layer 2 tane seçtiğimiz gibi
        self.fc1 = nn.Linear(28*28, 128) # ilk tam bağlı katmanı oluştur
        
        self.relu = nn.ReLU() # aktivasyon fonksiyonu oluştur
        
        self.fc2 = nn.Linear(128,64) # ikinci tam bağlı katmanı oluştur
        
        self.fc3 = nn.Linear(64,10) # çıktı katmani oluştur, bu output label 0-9 olduğu için 10 dedik
        
    def forward(self, x): # forward propagation: x -> görüntü
        
        # initial x = 28*28 görüntü
        x = self.flatten(x)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        x = self.relu(x)
        x = self.fc3(x) # output katmani

        return x

# model oluşturma ve derleme

#model = NeuralNetwork().to(device)

# kayıp fonksitonu ve optimizasyon algo belirleme

define_loss_and_optimizer = lambda model : (
    nn.CrossEntropyLoss(), # multiclass classification problem loss func
    optim.Adam(model.parameters(), lr= 0.001) # update weights with adam
    )

# criterion, optimizer = define_loss_and_optimizer(model)

# %% train

def train_model(model, train_loader, criterion, optimizer, epochs = 10):
    model.train() # modeli eğitim moduna alacağız
    train_losses = [] # herbir epoch sonundaki loss değerini bir listede tutacağız
    
    for epoch in range(epochs): # belirtilen epoch sayısı kadar eğitim yapılacak
        total_loss = 0 # toplam kayıp değeri
        
        for images, labels in train_loader:    # tüm eğitim verileri üzerinde iterasyon gerçekleştireceğiz
            images, labels = images.to(device), labels.to(device)
    
            optimizer.zero_grad() # gradyan sıfırlama
            predictions = model(images) # modeli uygula,forward pro
            loss = criterion(predictions, labels)# loss hesapla
            loss.backward()# gari yayılım yani gradyan hesaplama
            optimizer.step()# update weights
    
            total_loss = total_loss + loss.item()

        avg_loss = total_loss / len(train_loader) # ortalama kayıp hesabu
        train_losses.append(avg_loss)
        print(f"Epoch: {epoch+1}/{epochs}, loss: {avg_loss:.3f}")

    # loss graph
    plt.figure()
    plt.plot(range(1,epochs + 1), train_losses, marker = "o", linestyle="-",label = "train loss")
    plt.xlabel("Epochs")
    plt.ylabel("loss")
    plt.title("Training Loss")
    plt.legend()
    plt.show()
    
#train_model(model, train_loader, criterion, optimizer, epochs=10)
# %% test

def test_model(model, test_loader):
    model.eval() # modeli değerlendirme(evaluation) aldırk
    correct = 0 # doğru tahmin sayacı
    total = 0 # toplam veri sayaci
    
    with torch.no_grad(): # gradyan hesaplama gereksiz olduğundan kapattık
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            predictions = model(images)
            _, predicted = torch.max(predictions, 1) # en yüksek olasılıklı sınıfın etiketini bul
            total += labels.size(0) # toplam veri sayısını güncell
            correct += (predicted == labels).sum().item() # doğru tahminleri say
            
    print(f"Test accuracy : {100*correct/total:.3f}%")
    
#test_model(model,test_loader)

# %% main

if __name__ == "__main__":
    train_loader, test_loader = get_data_loaders() # veri yükleyicilerini al
    visualize_samples(train_loader, 5)
    model = NeuralNetwork().to(device)
    criterion, optimizer = define_loss_and_optimizer(model)
    train_model(model,train_loader,criterion,optimizer)
    test_model(model,test_loader)









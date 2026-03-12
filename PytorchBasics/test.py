import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import SGD

import matplotlib.pyplot as plt
import seaborn as sns

class BasicNN_train(nn.Module):
    def __init__(self):
        super().__init__()

        # Ağırlıklar ve biaslar tanımlanıyor. ReLU aktivasyon fonksiyonuna girilecek değerler
        self.w00 = nn.Parameter(torch.tensor(1.7), requires_grad=False)   # İlk weight(ağırlık)
        self.b00 = nn.Parameter(torch.tensor(-0.85), requires_grad=False) # ilk bias
        self.w01 = nn.Parameter(torch.tensor(-40.8), requires_grad=False) # ilk aktivasyon fonksiyonundan çıkan değeri çarpacağımız weight
        
        self.w10 = nn.Parameter(torch.tensor(12.6), requires_grad=False)  # ikinci aktivasyon fonksiyonuna girmeden ilk input ile çarpacağımız weight degeri
        self.b10 = nn.Parameter(torch.tensor(0.0), requires_grad=False)   # ikinci bias değeri
        self.w11 = nn.Parameter(torch.tensor(2.7), requires_grad=False)   # ikinci aktivasyon fonksiyonundan çıkan değerle çarpacağımız weight

        self.final_bias = nn.Parameter(torch.tensor(0.), requires_grad=True) # final bias'ı 0'a eşitleyip backpropagation ile optimal değerini bulmaya çalışcaz.

    def forward(self, input):
        input_to_top_relu = input * self.w00 + self.b00
        top_relu_output = F.relu(input_to_top_relu)
        scaled_top_relu_output = top_relu_output * self.w01

        input_to_bottom_relu = input * self.w10 + self.b10
        bottom_relu_output = F.relu(input_to_bottom_relu)
        scaled_bottom_relu_output = bottom_relu_output * self.w11

        input_to_final_relu = scaled_top_relu_output + scaled_bottom_relu_output + self.final_bias

        output = F.relu(input_to_final_relu)

        return output

def train_model(model, input_doses, target_values, epochs=100, lr=0.1):
    """
    Modeli eğiten fonksiyon
    
    """
    optimizer = SGD(model.parameters(), lr=lr)

    losses =  [] # loss değerlerini saklamak için

    for epoch in range(epochs):
        # forward pass
        predictions = model(input_doses)

        # loss calculation
        loss = F.mse_loss(predictions, target_values)

        # backward pass
        optimizer.zero_grad() # gradyanları(türevlerini) sıfırla
        loss.backward()       # gradyanları hesapla
        optimizer.step()      # parametreleri güncelle

        losses.append(loss.item())

        # her 10 epoch'ta bilgi yazdır
        if (epoch+1)%10 == 0:
            print(f"epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}")

    return losses

def plot_results(input_doses, output_values, title="Model Output"):
    """
    Sonuçları görselleştiren fonksiyon
    
    """
    sns.set_theme(style="whitegrid")
    sns.lineplot(x=input_doses,
                 y=output_values.detach(),
                 color='green',
                 linewidth=2.5)
    
    plt.ylabel('Effectiveness')
    plt.xlabel('Dose')
    plt.title(title)
    plt.show()



def main():
    input_doses = torch.linspace(start=0, end=1, steps=11)

    # Hedef değerler
    target_values = torch.tensor([0., 0.1, 0.3, 0.5, 0.7, 0.85, 0.95, 0.98, 0.99, 1.0, 1.0])
    
    model = BasicNN_train()
        
    # Eğitim öncesi çıktı
    print("Eğitim öncesi:")
    print(f"Final bias: {model.final_bias.item():.4f}")
    output_before = model(input_doses)
    plot_results(input_doses, output_before, 'Before Training')


    # Modeli eğit
    print("\nEğitim başlıyor...")
    losses = train_model(model, input_doses, target_values, epochs=100, lr=0.1)

    # Eğitim sonrası çıktı
    print("\nEğitim sonrası:")
    print(f"Final bias: {model.final_bias.item():.4f}")
    output_after = model(input_doses)
    plot_results(input_doses, output_after, 'After Training')

    # Loss grafiği
    plt.figure()
    plt.plot(losses)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Loss')
    plt.show()


if __name__ == '__main__':
    main()

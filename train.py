import torch
import torch.nn as nn
from data_loader import word2idx, idx2word, dataloader
from model import MyModel
import json

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
vocab_size = len(word2idx)
embed_dim = 256
hidden_dim = 512
n_layers = 2

model = MyModel(vocab_size, embed_dim, hidden_dim, n_layers).to(device)

# Loss function: CrossEntropy идеально подходит для задачи классификации (выбор слова из словаря)
criterion = nn.CrossEntropyLoss()

# Optimizer: Adam — классика, которая работает почти всегда
optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)


Epochs = 20
batch_size = 64
#learning_rate = 0.001


loss_history = []


model.train()

for epoch in range(Epochs):


    total_loss = 0

    for x ,y in dataloader:
        if x.size(0) != batch_size: continue # Пропускаем последний неполный батч


        x, y = x.to(device), y.to(device)

        hidden = model.init_hidden(batch_size)
        
        # Важно: отвязываем скрытое состояние от предыдущего батча (detach)
        hidden = tuple([each.data for each in hidden])
        
        model.zero_grad()
        
        output, hidden = model(x, hidden)
        loss = criterion(output, y)
        
        loss.backward()
        
        # "Clip gradients" — полезно для LSTM, чтобы градиенты не "взрывались"
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
        
        optimizer.step()
        
        total_loss += loss.item()

    avg_loss = total_loss / len(dataloader)
    loss_history.append(avg_loss)
    
    print(f'Эпоха: {epoch+1}/{Epochs}, Loss: {total_loss/len(dataloader):.4f}')


    if avg_loss <= 1.7:
        torch.save(model.state_dict(), f'shady_lstm_epoch_{epoch+1}.pth')
        break
        
    
    # Сохраняй модель каждые 10 эпох, чтобы не потерять прогресс
    if (epoch + 1) % 10 == 0:
        torch.save(model.state_dict(), f'shady_lstm_epoch_{epoch+1}.pth')


with open('loss_data.json', 'w') as f:
    json.dump(loss_history, f)
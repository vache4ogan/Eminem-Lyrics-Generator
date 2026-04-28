import torch.nn as nn
import torch

import json
from  data_loader import dataloader, word2idx, idx2word


class MyModel(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, n_layers):
        super(MyModel, self).__init__()

        # 1. Слой эмбеддингов: превращает индекс слова в вектор смыслов
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        
        # 2. LSTM слой: учится понимать связи между словами в последовательности
        # batch_first=True значит, что данные заходят в формате (батч, длина_фразы)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, n_layers, batch_first=True, dropout=0.5)
        
        # 3. Полносвязный слой: переводит "мысли" LSTM обратно в размер словаря
        # На выходе будет число для каждого слова из словаря — вероятность, что оно следующее
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x, hidden):
        # x: (batch_size, seq_length)
        
        # Превращаем индексы в векторы: (batch_size, seq_length, embed_dim)
        embeds = self.embedding(x)
        
        # Прогоняем через LSTM
        # out: (batch_size, seq_length, hidden_dim)
        out, hidden = self.lstm(embeds, hidden)
        
        # Нам нужно предсказать только ОДНО следующее слово.
        # Поэтому берем выход только последнего временного шага (последнего слова во фразе)
        out = out[:, -1, :] # становится (batch_size, hidden_dim)
        
        # Финальный рывок к словарю
        out = self.fc(out) # (batch_size, vocab_size)
        
        return out, hidden

    def init_hidden(self, batch_size):

        n_layers = self.lstm.num_layers
        hidden_dim = self.lstm.hidden_size
        # Метод для обнуления памяти LSTM перед каждой новой эпохой
        weight = next(self.parameters()).data
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        hidden = (weight.new_zeros(n_layers, batch_size, hidden_dim).to(device),
                  weight.new_zeros(n_layers, batch_size, hidden_dim).to(device))
        return hidden
    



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
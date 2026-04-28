import torch
import torch.nn as nn
from data_loader import word2idx, idx2word


SEQ_LENGTH = 10 
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
vocab_size = len(word2idx)
embed_dim = 256
hidden_dim = 512
n_layers = 2
SEQ_LENGTH = 10 # Твоё "окно" из кода даталоадера

# 2. Объявляем класс модели (он должен быть в коде или импортирован)
# Если класс MyModel в другом файле, напиши: from model_file import MyModel
class MyModel(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, n_layers):
        super(MyModel, self).__init__()

        # 1. Слой эмбеддингов: превращает индекс слова в вектор смыслов
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        
        # 2. LSTM слой: учится понимать связи между словами в последовательности
        # batch_first=True значит, что данные заходят в формате (батч, длина_фразы)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, n_layers, batch_first=True, dropout=0.2)
        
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
    

# 3. Создаем объект модели
model = MyModel(vocab_size, embed_dim, hidden_dim, n_layers).to(device)

# 4. Загружаем веса
# Выбери лучшую эпоху, например 20-ю
model_path = 'shady_lstm_epoch_10.pth' 

# map_location нужен на случай, если учил на GPU, а запускаешь на CPU
model.load_state_dict(torch.load(model_path, map_location=device))

# 5. ВАЖНО: Переводим модель в режим оценки (Inference)
model.eval()

print(f"Модель {model_path} успешно загружена!")




def generate_shady_verse(model, start_text, gen_len=30, temp=1.3):
    model.eval() # Переводим модель в режим проверки
    words = start_text.lower().split()
    
    # Индексы служебных токенов, которые мы НЕ хотим видеть в тексте
    unk_idx = word2idx.get('<UNK>')
    pad_idx = word2idx.get('<PAD>')

    with torch.no_grad():
        for _ in range(gen_len):
            # 1. Готовим входные данные (последние SEQ_LENGTH слов)
            x = [word2idx.get(w, unk_idx) for w in words[-SEQ_LENGTH:]]
            x = torch.tensor([x]).to(device)
            
            # 2. Прогон через модель
            hidden = model.init_hidden(1) # Батч сайз = 1 для одного предложения
            output, _ = model(x, hidden) 
            
            # --- ВОТ ТУТ МАГИЯ ---
            
            # 3. Убираем <UNK> и <PAD> из выбора (делаем их вероятность почти нулевой)
            output[0, unk_idx] = -1e10 
            output[0, pad_idx] = -1e10
            
            # 4. Применяем ТЕМПЕРАТУРУ
            # Делим логиты на температуру перед софтмаксом
            output = output / temp
            
            # 5. Превращаем в вероятности
            probs = torch.softmax(output, dim=-1)
            
            # 6. ВМЕСТО argmax используем multinomial (случайный выбор по вероятностям)
            # Это не даст модели зацикливаться
            next_word_idx = torch.multinomial(probs, 1).item()
            
            # 7. Добавляем слово в наш список
            words.append(idx2word[next_word_idx])
            
    return ' '.join(words)
# Пример использования:
print(generate_shady_verse(model, "the world is turning and i feel like"))
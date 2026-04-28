import torch
from torch.utils.data import Dataset, DataLoader
import re
from collections import Counter



# 1. Читаем файл
with open('data.txt', 'r', encoding='utf-8') as f:
    text = f.read().lower()

# 2. Чистим текст
# Удаляем [Verse...], [Chorus...] и прочее в скобках
text = re.sub(r'\[.*?\]', '', text)
# Оставляем только буквы и апострофы (для слов типа don't)
text = re.sub(r"[^a-z' ]", ' ', text)
# Убираем лишние пробелы
words = text.split()

print(f"Всего слов в датасете: {len(words)}")



# Считаем, сколько раз встречается каждое слово
word_counts = Counter(words)

# Оставим только те, что встретились хотя бы 2 раза (чтобы убрать редкий шум)
vocab = sorted([word for word, count in word_counts.items() if count >= 2])
vocab = ['<PAD>', '<UNK>'] + vocab # <UNK> для слов, которые встретились 1 раз

word2idx = {word: i for i, word in enumerate(vocab)}
idx2word = {i: word for i, word in enumerate(vocab)}

print(f"Размер словаря: {len(vocab)} уникальных слов")




SEQ_LENGTH = 10  # Длина фразы, на которой учимся
sequences = []

# Превращаем весь текст в список чисел
encoded_text = [word2idx.get(w, word2idx['<UNK>']) for w in words]

for i in range(len(encoded_text) - SEQ_LENGTH):
    # Берем кусочек и следующее за ним слово
    seq = encoded_text[i : i + SEQ_LENGTH + 1]
    sequences.append(seq)

print(f"Создано {len(sequences)} обучающих примеров")


#Класс датасета

class EminemDataset(Dataset):
    def __init__(self, sequences):
        self.sequences = torch.tensor(sequences)

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        # x — это первые SEQ_LENGTH слов, y — последнее (таргет)
        x = self.sequences[idx, :-1]
        y = self.sequences[idx, -1]
        return x, y

# Создаем объект датасета и загрузчик
dataset = EminemDataset(sequences)
# batch_size=64 значит, что за один раз модель увидит 64 примера
dataloader = DataLoader(dataset, batch_size=64, shuffle=True)

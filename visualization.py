import matplotlib.pyplot as plt
import json

try:
    with open('loss_data.json', 'r') as f:
        loss_history = json.load(f)
except FileNotFoundError:
    print("Файл с данными не найден! Сначала запусти обучение.")
    exit()


plt.figure(figsize=(10, 5))
plt.plot(loss_history, label='Training Loss', color='red', linewidth=2)
plt.title('Eminem AI Training Progress')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)



plt.savefig('loss_graph.png')

plt.show()


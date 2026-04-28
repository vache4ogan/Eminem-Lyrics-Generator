# 🎤 Slim Shady AI: Lyrics Generator

This is a deep learning project that uses a **Recurrent Neural Network (LSTM)** to generate lyrics in the style of Eminem. 

## 🚀 Features
- **Architecture**: 2-layer LSTM with 512 hidden units.
- **Regularization**: Dropout (0.5) to prevent overfitting.
- **Sampling**: Temperature-based generation for creative variety.
- **Dataset**: Trained on ~90,000 words from 455 Eminem tracks.

## 📊 Training Progress
The model was trained for 20+ epochs. I discovered that a Loss of ~1.5-1.7 provides the best balance between grammatical correctness and creative "freestyle" ability.

![Loss Graph](loss_graph.png)

## 📝 Example Output
> "the world is turning and i feel like i'm walkin' mathers 'cause i am whatever you say i am..."

## 🛠 How to use
1. Install dependencies: `pip install torch matplotlib`
2. Run generation: `python generate.py`
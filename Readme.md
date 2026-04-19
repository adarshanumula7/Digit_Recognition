## 0. MNIST Dataset

- **Dataset Source**: Loaded directly from `tensorflow.keras.datasets.mnist` (standard benchmark dataset).
- **Size**: 60,000 training images + 10,000 test images.
- **Image Format**: `28x28` grayscale handwritten digits (pixel values 0-255).
- **Output Classes**: 10 balanced classes (digits 0-9).

### Input for Model Training
- split the original 60,000 training samples into **50,000 for model training** and **10,000 for validation** (to monitor overfitting during training).
- Images are **flattened** from 2D (28x28) to 1D vectors of length **784** (one feature per pixel).
- Pixel intensities are **normalized** to the range [0, 1] by dividing by 255.0. This helps the newtwork converge faster and prevents exploding/vanishing gradients.
- For Deep Neural Networks (DNNs), each pixel intensity becomes an independent input feature.

### Output 
- The target is a categorical label (integer from 0 to 9).
- Output is manually one hot encoded.
- At inference, the model outputs a probability distribution over 10 classes via **Softmax**, and the final prediction is obtained using `argmax()`.

---

## 1. Deep Neural Networks
- **Architecture Type**: Fully-connected Feed-Forward Neural Network (Multi-Layer Perceptron).
- **Why this model?**: Every neuron in a layer is densely connected to every neuron in next layer. This allows the network to learn **any non-linear relationship** present in the flattened pixel data.
- **Layer Architecture**: 
```
Input(Flatten 28x28 -> 784 features)
        ↓
Dense Layer 1 (128 neurons, ReLU activation) 
        ↓
Dense Layer 2 (128 neurons, ReLU activation)
        ↓
Output Layer (10 neurons, Softmax activation)
```
- **Key Hyperparameters** (used in training):
- optimizer: 'rmsprop'
- Loss: 'categorical_crossentropy'
- Batch size: 64
- Epochs: 21
- Learning rate: default (0.001)

### Training & Results
- Achieved **~97.7% test accuracy** after 10 epochs.
- Training was fast and stable thanks to normalization and the sample architecture.
- **Visualization**: Accuracy and loss curves (training vs validation) were plotted to confirm the model was learning without severe overfitting.

### Disadvantages of Plain DNN on Image Data
- Treats each pixel as an **independent feature** -> loses all spatial information (no concepts of edges, shapes, or locality).
- Considers **all possible relationships** between the 784 pixels ->  leads to a huge number of parameters (~ 100k+ in this model) and higher risk of overfitting.
- Does **not scale well** to larger images (would explode in parameters).

**This Plain DNN serves as our baseline.** It gives us a solid accuracy, but the jump to CNNs (next section) clearly shows the power of learning spatial hierarchies automatically.


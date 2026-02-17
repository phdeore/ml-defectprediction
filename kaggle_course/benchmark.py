import tensorflow as tf
import time
import numpy as np

# 1. Create a larger synthetic dataset to ensure the GPU is saturated
# Small datasets often run faster on CPU due to GPU "dispatch overhead"
size = 5000
x_train = np.random.random((size, 64, 64, 3))
y_train = np.random.randint(0, 10, size=(size, 1))

def build_model():
    model = tf.keras.models.Sequential([
        tf.keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(64, 64, 3)),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dense(10, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy')
    return model

# 2. Benchmark CPU
print("\n--- Starting CPU Training ---")
with tf.device('/CPU:0'):
    model_cpu = build_model()
    start_cpu = time.time()
    # Training for 2 epochs for a quick test
    model_cpu.fit(x_train, y_train, epochs=2, batch_size=64, verbose=0)
    cpu_time = time.time() - start_cpu
    print(f"CPU Time: {cpu_time:.2f} seconds")

# 3. Benchmark GPU (Metal)
print("\n--- Starting GPU (Metal) Training ---")
with tf.device('/GPU:0'):
    model_gpu = build_model()
    start_gpu = time.time()
    model_gpu.fit(x_train, y_train, epochs=2, batch_size=64, verbose=0)
    gpu_time = time.time() - start_gpu
    print(f"GPU Time: {gpu_time:.2f} seconds")

# 4. Result
speedup = cpu_time / gpu_time
print(f"\nSpeedup: {speedup:.2f}x faster on GPU")
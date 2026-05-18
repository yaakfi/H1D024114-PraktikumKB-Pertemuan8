import os
# Konfigurasi untuk meminimalisir log TensorFlow (opsional, sesuai best practice dari pertemuan sebelumnya)
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Ubah ke 3 (FATAL) untuk memblokir I0000 dan warning dari backend C++
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import logging
import warnings
logging.getLogger('absl').setLevel('ERROR')
logging.getLogger('tensorflow').setLevel(logging.FATAL)
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten, Conv2D, MaxPooling2D, Input
from tensorflow.keras.preprocessing.image import ImageDataGenerator  # type: ignore

def main():
    print("="*50)
    print("PRAKTIKUM 8: JARINGAN SYARAF TIRUAN 3 (CNN)")
    print("="*50)

    # 4. Mempersiapkan ImageDataGenerator untuk data latih dan data validasi
    dataset_path = "./rockpaperscissors"
    
    print("\n[1] Mempersiapkan Data Generator (Training & Validation)...")
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=0.2
    )

    train_generator = train_datagen.flow_from_directory(
        dataset_path,
        target_size=(150, 150),
        batch_size=32,
        class_mode='categorical',
        classes=['rock', 'paper', 'scissors'],
        subset='training'
    )

    validation_generator = train_datagen.flow_from_directory(
        dataset_path,
        target_size=(150, 150),
        batch_size=32,
        class_mode='categorical',
        classes=['rock', 'paper', 'scissors'],
        subset='validation'
    )

    # 5. Membangun arsitektur model CNN
    print("\n[2] Membangun Model CNN...")
    model = Sequential([
        Input(shape=(150, 150, 3)),
        Conv2D(32, (3,3), activation='relu'),
        MaxPooling2D(2, 2),
        Conv2D(64, (3,3), activation='relu'),
        MaxPooling2D(2, 2),
        Conv2D(128, (3,3), activation='relu'),
        MaxPooling2D(2, 2),
        Flatten(),
        Dense(512, activation='relu'),
        Dense(3, activation='softmax')
    ])

    print("\n[Ringkasan Model Arsitektur]")
    model.summary()

    # 6. Melakukan kompilasi model
    print("\n[3] Kompilasi Model...")
    model.compile(
        loss='categorical_crossentropy',
        optimizer='adam',
        metrics=['accuracy']
    )

    # 7. Model fitting (pelatihan model)
    print("\n[4] Memulai Proses Pelatihan Model (Epochs=10)...")
    history = model.fit(
        train_generator,
        validation_data=validation_generator,
        epochs=10
    )

    # 8. Mengevaluasi performa model terhadap data validasi
    print("\n[5] Evaluasi Model pada Data Validasi...")
    val_loss, val_acc = model.evaluate(validation_generator)
    print(f'Validation loss: {val_loss}')
    print(f'Validation accuracy: {val_acc}')

    # 9. Mencoba memprediksi hasil model pada gambar baru dari dataset validasi
    print("\n[6] Memprediksi Hasil (Probabilitas tiap kelas)...")
    predictions = model.predict(validation_generator)
    print("Hasil Array Probabilitas Prediksi:")
    print(predictions)

    print("\n[Selesai] Praktikum 8 berhasil dijalankan!")

if __name__ == "__main__":
    main()

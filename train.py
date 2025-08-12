import os
import random
import numpy as np
import cv2
from tensorflow.keras import layers, models, backend as K
import tensorflow as tf
from sklearn.model_selection import train_test_split
import imgaug.augmenters as iaa

# === Configs ===
CHAR_DATA_DIR = '/content/character_dataset1'
WORD_DATA_DIR = '/content/merged_dataset1'
IMG_WIDTH = 128
IMG_HEIGHT = 32
MAX_WORD_LEN = 5
BATCH_SIZE = 32
EPOCHS = 20
CHARACTERS = "abcdefghijklmnopqrstuvwxyz"

# === Augmenters ===
base_augmenter = iaa.Sequential([
    iaa.Affine(rotate=(-5, 5), shear=(-5, 5)),
    iaa.AdditiveGaussianNoise(scale=(0, 0.02 * 255)),
    iaa.PerspectiveTransform(scale=(0.02, 0.05))
])

cursive_augmenter = iaa.Sequential([
    iaa.ShearX((-10, 10)),
    iaa.ShearY((-5, 5)),
    iaa.PerspectiveTransform(scale=(0.02, 0.06)),
    iaa.PiecewiseAffine(scale=(0.02, 0.04)),
    iaa.Sometimes(0.6, iaa.GaussianBlur(sigma=(0.0, 0.8))),
    iaa.Sometimes(0.4, iaa.AdditiveGaussianNoise(scale=(0, 0.02 * 255))),
])

# === Utility functions ===
def load_char_dataset(char_dir):
    images, labels = [], []
    for label_folder in os.listdir(char_dir):
        label_folder_lower = label_folder.lower()
        if os.path.isdir(os.path.join(char_dir, label_folder)) and label_folder_lower in CHARACTERS:
            for fname in os.listdir(os.path.join(char_dir, label_folder)):
                if fname.lower().endswith('.png'):
                    img_path = os.path.join(char_dir, label_folder, fname)
                    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                    img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
                    img = img.astype(np.float32) / 255.0
                    images.append(img)
                    labels.append(label_folder_lower)
    return images, labels

def load_word_dataset(word_dir):
    images, labels, word_classes = [], [], []
    for word_class in os.listdir(word_dir):
        word_class_lower = word_class.lower()
        word_path = os.path.join(word_dir, word_class)
        if os.path.isdir(word_path) and len(word_class_lower) <= MAX_WORD_LEN:
            for fname in os.listdir(word_path):
                if fname.lower().endswith('.png'):
                    img_path = os.path.join(word_path, fname)
                    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                    img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
                    img = img.astype(np.float32) / 255.0
                    images.append(img)
                    labels.append(word_class_lower)
            word_classes.append(word_class_lower)
    return images, labels, sorted(list(set(word_classes)))

def encode_label(label, char_list=CHARACTERS):
    return [char_list.index(c) for c in label if c in char_list]

def pad_label(encoded_label, max_len=MAX_WORD_LEN):
    padded = encoded_label + [-1] * (max_len - len(encoded_label))
    return np.array(padded)

def preprocess_images(images):
    return np.expand_dims(np.array(images), axis=-1)

# === Cursive-like synthetic words ===
def create_synthetic_words(char_images, char_labels, num_samples=1000, cursive=True):
    synthetic_images, synthetic_labels = [], []
    char_dict = {}
    for img, label in zip(char_images, char_labels):
        char_dict.setdefault(label, []).append(img)

    for _ in range(num_samples):
        chosen_len = random.randint(1, MAX_WORD_LEN)
        chosen_chars = random.choices(list(char_dict.keys()), k=chosen_len)
        label = ''.join(chosen_chars)

        imgs_to_concat = []
        for c in chosen_chars:
            img = random.choice(char_dict[c])
            imgs_to_concat.append((img * 255).astype(np.uint8))

        # Create overlap for cursive effect
        if cursive:
            overlap_px = random.randint(3, 8)
            concat_img = imgs_to_concat[0]
            for next_img in imgs_to_concat[1:]:
                concat_img = np.hstack((concat_img[:, :-overlap_px], next_img))
            concat_img = cursive_augmenter(image=concat_img)
        else:
            concat_img = np.hstack(imgs_to_concat)

        concat_img = cv2.resize(concat_img, (IMG_WIDTH, IMG_HEIGHT))
        concat_img = concat_img.astype(np.float32) / 255.0
        synthetic_images.append(concat_img)
        synthetic_labels.append(label)

    return synthetic_images, synthetic_labels

# === Data generator ===
def data_generator(images, labels, batch_size, time_steps):
    n = len(images)
    while True:
        idxs = np.random.choice(n, batch_size)
        batch_images, batch_labels = [], []
        input_length, label_length = [], []

        for i in idxs:
            img = images[i]
            img = (base_augmenter(images=[(img * 255).astype(np.uint8)])[0] / 255.0)
            batch_images.append(img)
            encoded = encode_label(labels[i])
            batch_labels.append(pad_label(encoded))
            input_length.append(time_steps)
            label_length.append(len(encoded))

        batch_images = preprocess_images(batch_images)
        batch_labels = np.array(batch_labels).astype(np.int32)
        input_length = np.array(input_length).reshape(-1, 1).astype(np.int32)
        label_length = np.array(label_length).reshape(-1, 1).astype(np.int32)

        inputs = {
            'input_data': batch_images,
            'labels': batch_labels,
            'input_length': input_length,
            'label_length': label_length
        }
        outputs = np.zeros(batch_size)
        yield inputs, outputs

# === Model Definition ===
def build_crnn_model(img_w=IMG_WIDTH, img_h=IMG_HEIGHT, n_classes=len(CHARACTERS)+1):
    input_data = layers.Input(name='input_data', shape=(img_h, img_w, 1), dtype='float32')
    x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(input_data)
    x = layers.MaxPooling2D(pool_size=(2, 2))(x)
    x = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)
    x = layers.MaxPooling2D(pool_size=(2, 2))(x)

    conv_shape = tf.keras.backend.int_shape(x)
    time_steps = conv_shape[2]
    x = layers.Reshape(target_shape=(conv_shape[2], conv_shape[1] * conv_shape[3]))(x)

    x = layers.Bidirectional(layers.LSTM(128, return_sequences=True, dropout=0.25))(x)
    x = layers.Bidirectional(layers.LSTM(64, return_sequences=True, dropout=0.25))(x)

    y_pred = layers.Dense(n_classes, activation='softmax')(x)

    labels = layers.Input(name='labels', shape=(MAX_WORD_LEN,), dtype='int32')
    input_length = layers.Input(name='input_length', shape=(1,), dtype='int32')
    label_length = layers.Input(name='label_length', shape=(1,), dtype='int32')

    def ctc_lambda_func(args):
        y_pred, labels, input_length, label_length = args
        return K.ctc_batch_cost(labels, y_pred, input_length, label_length)

    loss_out = layers.Lambda(ctc_lambda_func, output_shape=(1,), name='ctc')(
        [y_pred, labels, input_length, label_length])

    model = models.Model(inputs=[input_data, labels, input_length, label_length], outputs=loss_out)
    model.compile(optimizer='adam', loss=lambda y_true, y_pred: y_pred)
    return model, time_steps

# === Train Phases ===
def train_phase(phase_num):
    print(f"\n=== Training Phase {phase_num} ===")

    if phase_num == 1:
        char_imgs, char_labels = load_char_dataset(CHAR_DATA_DIR)
        model, time_steps = build_crnn_model()
        gen = data_generator(char_imgs, char_labels, BATCH_SIZE, time_steps)
        model.fit(gen, steps_per_epoch=100, epochs=EPOCHS)
        model.save('phase1_char_model.keras')

    elif phase_num == 2:
        char_imgs, char_labels = load_char_dataset(CHAR_DATA_DIR)
        synth_imgs, synth_labels = create_synthetic_words(char_imgs, char_labels, num_samples=2000, cursive=True)
        word_imgs, word_labels, _ = load_word_dataset(WORD_DATA_DIR)
        real_imgs, real_labels = [], []
        for img, lbl in zip(word_imgs, word_labels):
            if len(lbl) <= MAX_WORD_LEN:
                real_imgs.append(img)
                real_labels.append(lbl)

        combined_imgs = synth_imgs + real_imgs
        combined_labels = synth_labels + real_labels

        model, time_steps = build_crnn_model()
        try:
            model.load_weights('phase1_char_model.keras')
        except:
            pass
        gen = data_generator(combined_imgs, combined_labels, BATCH_SIZE, time_steps)
        model.fit(gen, steps_per_epoch=150, epochs=EPOCHS)
        model.save('phase2_word_model.keras')

    elif phase_num == 3:
        word_imgs, word_labels, word_classes = load_word_dataset(WORD_DATA_DIR)
        train_classes, val_classes = train_test_split(word_classes, test_size=0.2, random_state=42)
        train_imgs, train_labels = [], []
        for img, lbl in zip(word_imgs, word_labels):
            if lbl in train_classes:
                train_imgs.append(img)
                train_labels.append(lbl)

        char_imgs, char_labels = load_char_dataset(CHAR_DATA_DIR)
        synth_imgs, synth_labels = create_synthetic_words(char_imgs, char_labels, num_samples=2000, cursive=True)
        train_imgs += synth_imgs
        train_labels += synth_labels

        model, time_steps = build_crnn_model()
        try:
            model.load_weights('phase2_word_model.keras')
        except:
            pass
        gen = data_generator(train_imgs, train_labels, BATCH_SIZE, time_steps)
        model.fit(gen, steps_per_epoch=200, epochs=EPOCHS)
        model.save('phase3_word_model.keras')

        np.save('train_classes.npy', train_classes)
        np.save('val_classes.npy', val_classes)

    elif phase_num == 4:
        word_imgs, word_labels, _ = load_word_dataset(WORD_DATA_DIR)
        train_classes = np.load('train_classes.npy', allow_pickle=True)
        val_classes = np.load('val_classes.npy', allow_pickle=True)
        val_imgs, val_labels = [], []
        for img, lbl in zip(word_imgs, word_labels):
            if lbl in val_classes:
                val_imgs.append(img)
                val_labels.append(lbl)

        model, time_steps = build_crnn_model()
        model.load_weights('phase3_word_model.keras')
        gen = data_generator(val_imgs, val_labels, BATCH_SIZE, time_steps)
        results = model.evaluate(gen, steps=50)
        print(f"Evaluation loss on unseen words: {results}")

if __name__ == '__main__':
    for phase in range(1, 4):
        train_phase(phase)
    train_phase(4)

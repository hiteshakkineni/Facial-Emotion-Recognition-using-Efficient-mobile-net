import os, cv2, shutil, warnings, zipfile
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from IPython.display import FileLink

from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV3Large
from tensorflow.keras.applications.mobilenet_v3 import preprocess_input
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, LearningRateScheduler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report

warnings.filterwarnings("ignore")
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# ================= CONFIG =================
IMG_SIZE = 260
BATCH_SIZE = 64
EPOCHS_STAGE1 = 25
EPOCHS_STAGE2 = 40

RAW_TRAIN_DIR = "/kaggle/input/datasets/akkinenisaihitesh/emotions-dataset/emotions_dataset/train"
RAW_TEST_DIR  = "/kaggle/input/datasets/akkinenisaihitesh/emotions-dataset/emotions_dataset/test"

PREP_TRAIN_DIR = "/kaggle/working/preprocessed/train"
PREP_TEST_DIR  = "/kaggle/working/preprocessed/test"

MODEL_PATH = "/kaggle/working/mobilenet_emotion.keras"

# Delete old preprocessing
shutil.rmtree('/kaggle/working/preprocessed', ignore_errors=True)

# ================= CLAHE PREPROCESS =================
def preprocess_and_save(src_dir, dst_dir, img_size):
    src_dir = Path(src_dir)
    dst_dir = Path(dst_dir)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4,4))

    for emotion_folder in sorted(src_dir.iterdir()):
        if not emotion_folder.is_dir():
            continue

        out_folder = dst_dir / emotion_folder.name
        out_folder.mkdir(parents=True, exist_ok=True)

        for img_path in emotion_folder.glob("*.*"):
            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            img = clahe.apply(img)
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            img = cv2.resize(img, (img_size, img_size))
            cv2.imwrite(str(out_folder / img_path.name), img)

preprocess_and_save(RAW_TRAIN_DIR, PREP_TRAIN_DIR, IMG_SIZE)
preprocess_and_save(RAW_TEST_DIR, PREP_TEST_DIR, IMG_SIZE)

# ================= DATA GENERATORS =================
train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=25,
    width_shift_range=0.15,
    height_shift_range=0.15,
    shear_range=0.15,
    zoom_range=[0.80, 1.20],
    horizontal_flip=True,
    brightness_range=[0.75, 1.30],
    fill_mode='nearest',
    validation_split=0.15
)

train_generator = train_datagen.flow_from_directory(
    PREP_TRAIN_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="training"
)

val_generator = train_datagen.flow_from_directory(
    PREP_TRAIN_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="validation"
)

test_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)
test_generator = test_datagen.flow_from_directory(
    PREP_TEST_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False
)

NUM_CLASSES = train_generator.num_classes
EMOTION_LABELS = list(train_generator.class_indices.keys())

# ================= CLASS WEIGHTS =================
classes = train_generator.classes
class_weights = compute_class_weight("balanced",
                                     classes=np.unique(classes),
                                     y=classes)
class_weights = dict(enumerate(class_weights))

# ================= MIXUP =================
def mixup_generator(generator, class_weights, alpha=0.2):
    while True:
        x, y = next(generator)
        lam = np.random.beta(alpha, alpha)
        index = np.random.permutation(len(x))

        x_mix = lam * x + (1 - lam) * x[index]
        y_mix = lam * y + (1 - lam) * y[index]

        # Apply class weights
        weights = np.sum(y_mix * np.array(list(class_weights.values())), axis=1)

        yield x_mix, y_mix, weights


# ================= MODEL =================
base_model = MobileNetV3Large(
    weights="imagenet",
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)
base_model.trainable = False

inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
x = base_model(inputs, training=False)

x = layers.GlobalAveragePooling2D()(x)
x = layers.BatchNormalization()(x)

x = layers.Dense(1024, activation="swish")(x)
x = layers.Dropout(0.5)(x)

x = layers.Dense(512, activation="swish")(x)
x = layers.Dropout(0.4)(x)

x = layers.Dense(256, activation="swish")(x)
x = layers.Dropout(0.3)(x)

outputs = layers.Dense(NUM_CLASSES, activation='softmax')(x)
model = tf.keras.Model(inputs, outputs)

# ================= LABEL SMOOTHING =================
def label_smoothing_loss(smoothing=0.1):
    def loss_fn(y_true, y_pred):
        n = tf.cast(tf.shape(y_true)[-1], tf.float32)
        y_true = y_true * (1.0 - smoothing) + smoothing / n
        return tf.keras.losses.categorical_crossentropy(y_true, y_pred)
    return loss_fn

# ================= COSINE LR =================
def cosine_lr(epoch, total_epochs, lr_max, lr_min=1e-6):
    return float(lr_min + 0.5*(lr_max-lr_min)*(1+np.cos(np.pi*epoch/total_epochs)))

lr_scheduler = LearningRateScheduler(
    lambda ep: cosine_lr(ep, EPOCHS_STAGE1, 1e-3, 1e-5)
)

early_stop = EarlyStopping(monitor='val_accuracy', patience=6, restore_best_weights=True)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.3, patience=4)

# ================= STAGE 1 =================
model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss=label_smoothing_loss(0.1),
    metrics=["accuracy"]
)

train_mixup = mixup_generator(train_generator, class_weights)

history1 = model.fit(
    train_mixup,
    steps_per_epoch=len(train_generator),
    validation_data=val_generator,
    epochs=EPOCHS_STAGE1,
    callbacks=[early_stop, reduce_lr, lr_scheduler]
)

# ================= STAGE 2 =================
base_model.trainable = True
total_layers = len(base_model.layers)
freeze_until = int(total_layers * 0.35)

for i, layer in enumerate(base_model.layers):
    if i < freeze_until:
        layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-4),
    loss=label_smoothing_loss(0.05),
    metrics=["accuracy"]
)

history2 = model.fit(
    train_mixup,
    steps_per_epoch=len(train_generator),
    validation_data=val_generator,
    epochs=EPOCHS_STAGE2,
    callbacks=[early_stop, reduce_lr]
)

# ================= SAVE MODEL =================
model.save(MODEL_PATH)

# Zip for download
zip_path = '/kaggle/working/mobilenet_model.zip'
with zipfile.ZipFile(zip_path, 'w') as z:
    z.write(MODEL_PATH)

FileLink(zip_path)

# ================= GRAPHS =================
acc = history1.history['accuracy'] + history2.history['accuracy']
val_acc = history1.history['val_accuracy'] + history2.history['val_accuracy']
loss = history1.history['loss'] + history2.history['loss']
val_loss = history1.history['val_loss'] + history2.history['val_loss']

plt.figure()
plt.plot(acc)
plt.plot(val_acc)
plt.title("Accuracy")
plt.legend(["Train","Validation"])
plt.show()

plt.figure()
plt.plot(loss)
plt.plot(val_loss)
plt.title("Loss")
plt.legend(["Train","Validation"])
plt.show()

# ================= TEST TIME AUGMENTATION =================
def tta_predict(model, test_dir, img_size, batch_size, n_augments=5):
    all_preds = []
    for i in range(n_augments):
        gen = ImageDataGenerator(
            preprocessing_function=preprocess_input,
            horizontal_flip=True,
            brightness_range=[0.9,1.1]
        )
        g = gen.flow_from_directory(
            test_dir,
            target_size=(img_size, img_size),
            batch_size=batch_size,
            class_mode="categorical",
            shuffle=False
        )
        preds = model.predict(g, verbose=0)
        all_preds.append(preds)
    return np.mean(all_preds, axis=0)

y_pred_proba = tta_predict(model, PREP_TEST_DIR, IMG_SIZE, BATCH_SIZE)
y_pred = np.argmax(y_pred_proba, axis=1)
y_true = test_generator.classes

tta_acc = accuracy_score(y_true, y_pred)
print("Final TTA Accuracy:", tta_acc*100)

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt='d',
            xticklabels=EMOTION_LABELS,
            yticklabels=EMOTION_LABELS)
plt.show()

# ================= CLASSIFICATION REPORT =================
print("\n--- Classification Report (With TTA) ---")
print(classification_report(y_true, y_pred, target_names=EMOTION_LABELS))
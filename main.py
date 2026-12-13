import os
import sys
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, losses
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
import tkinter as tk
from tkinter import filedialog, Label, Button
from PIL import Image, ImageTk

# --- VERIFICARE ȘI SETARE GPU ---
print("Python:", sys.executable)
print("GPU list:", tf.config.list_physical_devices('GPU'))

gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"GPU activat: {gpus[0].name}")
    except RuntimeError as e:
        print(e)

# --- 1. PARAMETRI DE BAZĂ ȘI EXPLICAȚII ---
# BATCH SIZE: Reprezintă numărul de imagini procesate simultan de rețea înainte de a-și actualiza ponderile.
# De ce 32? Este un echilibru optim (standard în industrie). Prea mic = antrenare lentă și instabilă.
# Prea mare = necesită memorie VRAM enormă pe GPU și poate duce la o generalizare mai slabă.
batch_size = 32

img_height = 224  # Dimensiune standard pt CNN-uri (VGG, ResNet)
img_width = 224

data_dir = 'Metal_Imperfections'

# --- 2. DISTRIBUȚIA PE CLASE ---
print("\n--- Distribuția imaginilor pe clase ---")
for class_folder in os.listdir(data_dir):
    folder_path = os.path.join(data_dir, class_folder)
    if os.path.isdir(folder_path):
        num_images = len(os.listdir(folder_path))
        print(f"Clasa {class_folder}: {num_images} imagini")
print("---------------------------------------\n")

# --- 3. SETURI DE DATE: Antrenare (64%), Validare (16%), Testare (20%) ---
# Etapa 1: 80% train complet / 20% test (batch_size=None => imagini individuale, nu loturi)
full_train_ds = tf.keras.utils.image_dataset_from_directory(
    data_dir,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=(img_height, img_width),
    batch_size=None)

test_ds = tf.keras.utils.image_dataset_from_directory(
    data_dir,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=(img_height, img_width),
    batch_size=None)

class_names = full_train_ds.class_names
print("Clasele gasite:", class_names)
num_classes = len(class_names)

# Etapa 2: din cei 80%, 20% pentru validare (adica 16% din total)
n_full_train = full_train_ds.cardinality().numpy()
val_size = int(0.2 * n_full_train)

# Amestecam o singura data (reshuffle_each_iteration=False), ca sa nu se mute
# imagini intre train si validare de la o epoca la alta
full_train_ds = full_train_ds.shuffle(n_full_train, seed=123, reshuffle_each_iteration=False)

val_ds = full_train_ds.take(val_size).batch(batch_size)
train_ds = full_train_ds.skip(val_size).batch(batch_size)
test_ds = test_ds.batch(batch_size)

print(
    f"Train: {n_full_train - val_size} imagini | Validare: {val_size} imagini | Test: {test_ds.cardinality().numpy()} loturi")

# --- 4. PREPROCESARE ȘI AUGMENTARE ---
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.2),
])

# --- 5. ARHITECTURA MODELULUI ---
model = models.Sequential([
    data_augmentation,
    layers.Rescaling(1. / 255, input_shape=(img_height, img_width, 3)),

    layers.Conv2D(32, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(128, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),

    layers.Flatten(),

    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),

    layers.Dense(num_classes, activation='softmax')
])

model.build(input_shape=(None, img_height, img_width, 3))
model.summary()

# --- 6. RATA DE ÎNVĂȚARE, OPTIMIZATOR ȘI FUNCȚIA COST ---
# LEARNING RATE (Rata de învățare): Stabilește cât de mult se ajustează rețeaua la fiecare pas.
# De ce 0.001? Este valoarea de start perfectă. Prea mare (ex. 0.1) = rețeaua sare peste soluția optimă (nu converge).
# Prea mică (ex. 0.00001) = durează enorm de mult să învețe și se poate bloca în minime locale.
learning_rate = 0.001

# OPTIMIZATOR: Algoritmul care minimizează eroarea.
# De ce Adam? Combină avantajele din AdaGrad și RMSProp. Ajustează automat rata de învățare pentru fiecare parametru în parte,
# ducând la o antrenare mult mai rapidă și stabilă comparativ cu metodele clasice (SGD).
optimizer = optimizers.Adam(learning_rate=learning_rate)

# FUNCȚIA COST (Loss Function): Măsoară "cât de mult greșește" modelul.
# De ce SparseCategoricalCrossentropy? Pentru că facem clasificare Multi-Clasă (mai mult de 2 defecte)
# și etichetele noastre vin sub formă de numere întregi (0, 1, 2, 3, 4, 5) din image_dataset_from_directory, nu sub formă de vectori one-hot.
loss_function = losses.SparseCategoricalCrossentropy()

model.compile(
    optimizer=optimizer,
    loss=loss_function,
    metrics=['accuracy']
)

# Early stopping: se opreste daca val_accuracy nu mai creste timp de 8 epoci
early_stop = tf.keras.callbacks.EarlyStopping(
    monitor='val_accuracy',
    mode='max',
    patience=8,
    restore_best_weights=True
)

epochs = 50  # maxim 50 de epoci; early stop opreste mai devreme daca nu mai progreseaza

# --- 7. ANTRENARE ---
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=epochs,
    callbacks=[early_stop]
)

# --- 8. GRAFICE ---
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Accuracy Train')
plt.plot(history.history['val_accuracy'], label='Accuracy Validare')
plt.title('Acuratetea in timpul antrenarii')
plt.xlabel('Epoca')
plt.ylabel('Acuratete')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Loss Train')
plt.plot(history.history['val_loss'], label='Loss Validare')
plt.title('Eroarea (Loss) in timpul antrenarii')
plt.xlabel('Epoca')
plt.ylabel('Loss')
plt.legend()
plt.show()

# --- 9. EVALUARE PE SETUL DE TESTARE ---
y_true = []
y_pred_probs = []

for images, labels in test_ds:
    y_true.extend(labels.numpy())
    preds = model.predict(images, verbose=0)
    y_pred_probs.extend(preds)

y_true = np.array(y_true)
y_pred = np.argmax(y_pred_probs, axis=1)

print("\nRaport de clasificare pe setul de TEST:")
print(classification_report(y_true, y_pred, target_names=class_names))

cm = confusion_matrix(y_true, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
fig, ax = plt.subplots(figsize=(8, 8))
disp.plot(cmap='Blues', values_format='d', ax=ax, colorbar=False)
plt.title("Matricea de Confuzie (Test Data)")
plt.show()

model.save('model_defecte.keras')

# _________ALTA SECTIUNE DE COD___________(Pt a fi mai usor de rulat)


# ==========================================
# --- 10. INTERFAȚĂ GRAFICĂ (GUI) MODERNIZATĂ ---
# ==========================================
import os
import tkinter as tk
import numpy as np
from tkinter import filedialog, Label, Button
from PIL import Image, ImageTk
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, losses

img_height = 224
img_width = 224
class_names = ['crazing', 'inclusion', 'patches', 'pitted_surfaces', 'rolled_in_scale',
               'scratches']  # in ordine alfabetica, ca in image_dataset_from_directory

model = tf.keras.models.load_model('model_defecte.keras')

# --- Paletă de culori pastelate și setări font ---
BG_COLOR = "#F7F9F9"  # Fundal (foarte deschis, un gri-albăstrui pastelat)
BTN_COLOR = "#AEC6CF"  # Albastru pastelat pentru buton
TEXT_COLOR = "#5C6B73"  # Culoare text (suficient de închisă pentru contrast și lizibilitate)
FONT_MAIN = ("Helvetica", 11)
FONT_TITLE = ("Helvetica", 16, "bold")


def predict_image():
    # Deschide fereastra pentru a alege o imagine
    filepath = filedialog.askopenfilename(
        title="Selectează o imagine cu un defect",
        filetypes=(("Image files", "*.jpg *.jpeg *.png"), ("All files", "*.*"))
    )

    if not filepath:
        return

    # Extrage și afișează numele fișierului
    filename = os.path.basename(filepath)
    filename_label.configure(text=f"📄 Fișier: {filename}")

    # Încarcă imaginea pt a fi afișată în GUI
    img_display = Image.open(filepath)
    img_display = img_display.resize((250, 250))
    img_tk = ImageTk.PhotoImage(img_display)

    panel.configure(image=img_tk)
    panel.image = img_tk

    # Preprocesare imagine pentru model
    img_array = tf.keras.utils.load_img(filepath, target_size=(img_height, img_width))
    img_array = tf.keras.utils.img_to_array(img_array)
    img_array = tf.expand_dims(img_array, 0)  # Creează un batch de dimensiune 1

    # Predicție
    predictions = model.predict(img_array)
    predicted_class_index = np.argmax(predictions[0])
    predicted_class_name = class_names[predicted_class_index]
    confidence = np.max(predictions[0]) * 100

    # Actualizare text rezultat
    # Folosim nuanțe mai blânde (verde pastel / portocaliu pastel)
    result_color = "#77DD77" if confidence > 70 else "#FFB347"

    result_label.configure(
        text=f"Rezultat: {predicted_class_name}\nÎncredere: {confidence:.2f}%",
        fg=result_color
    )


# Creare fereastră principală Tkinter
root = tk.Tk()
root.title("Detector Imperfecțiuni Metalice")
root.geometry("450x550")
root.configure(bg=BG_COLOR)  # Aplicare culoare fundal

# Titlu
title_label = Label(root, text="Testează o imagine nouă", font=FONT_TITLE, bg=BG_COLOR, fg=TEXT_COLOR)
title_label.pack(pady=(25, 15))

# Buton Încărcare (Flat design, fără margini 3D)
btn_upload = Button(
    root,
    text="ÎNCARCĂ IMAGINEA",
    command=predict_image,
    font=("Helvetica", 11, "bold"),
    bg=BTN_COLOR,
    fg="white",
    activebackground="#9AB8C2",  # Culoare ușor modificată la apăsare
    activeforeground="white",
    relief="flat",  # Elimină aspectul de buton vechi 3D
    cursor="hand2",  # Arată iconița de mână când ești peste el
    padx=20,
    pady=10
)
btn_upload.pack(pady=10)

# Etichetă pentru numele fișierului
filename_label = Label(root, text="Niciun fișier selectat", font=FONT_MAIN, bg=BG_COLOR, fg=TEXT_COLOR)
filename_label.pack(pady=5)

# Container pentru imagine
panel = Label(root, bg=BG_COLOR)
panel.pack(pady=15)

# Etichetă pentru rezultat
result_label = Label(root, text="- Aștept imagine -", font=("Helvetica", 14, "bold"), bg=BG_COLOR, fg=TEXT_COLOR)
result_label.pack(pady=10)

# Pornește bucla aplicației
root.mainloop()
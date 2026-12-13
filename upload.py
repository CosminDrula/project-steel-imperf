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
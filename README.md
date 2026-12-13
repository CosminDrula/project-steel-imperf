# Cuvânt înainte
Acest proiect a fost realizat pentru laboratorul de Rețele Neuronale și Logică Fuzzy la [FACE](https://ace.ucv.ro/)
<img width="409" height="91" alt="ACE_Logo" src="https://github.com/user-attachments/assets/740ad4e4-fe36-4060-bd4f-371c1d686f40" />

Proiect realizat de Dumitrescu Denisa și Drulă Andrei Cosmin.
# Descriere           
Scopul acestui program este clasificarea imperfecțiunilor de suprafață ale oțelului laminat.

Acest proiect este o aplicație de viziune artificială (Computer Vision) scrisă în Python, care antrenează o rețea neuronală convoluțională (CNN) folosind **TensorFlow/Keras** pentru a detecta și clasifica automat 6 tipuri de defecte ale suprafețelor metalice. Proiectul include atât pipeline-ul de antrenare și evaluare a modelului, cât și o interfață grafică (GUI) realizată cu **Tkinter** pentru testarea rapidă a imaginilor noi.

Dataset-ul utilizat pentru antrenarea și validarea modelului: [NEU Surface Defect Database](https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database) pe Kaggle.

---

# Declarație privind utilizarea Inteligenței Artificiale
În dezvoltarea acestui proiect au fost utilizate instrumente de Inteligență Artificială generativă pentru:
* Asistență în scrierea, structurarea și comentarea codului Python;
* Optimizarea arhitecturii rețelei neuronale și a interfeței grafice Tkinter;

Toate fragmentele de cod și configurațiile au fost revizuite, testate și validate manual pentru a asigura funcționarea corectă pe setul de date specificat.

---

## Arhitectura modelului

Programul este împărțit în două componente(programe) principale:

1. **Antrenarea și Evaluarea Modelului (`train`):**
   * **Suport GPU:** Detectează automat plăcile video compatibile și activează creșterea dinamică a memoriei (`memory_growth`).
   * **Împărțirea Datelor:** Setul de date este împărțit automat în **64% Antrenare**, **16% Validare** și **20% Testare** (imagini redimensionate la `224x224` pixeli).
   * **Augmentare & Arhitectură CNN:** Utilizează augmentare în timp real (`RandomFlip`, `RandomRotation`), normalizare (`Rescaling`), 3 blocuri convoluționale (`Conv2D` + `MaxPooling2D`), un strat dens cu `Dropout(0.5)` pentru prevenirea supra-învățării (overfitting) și ieșire `Softmax`.
   * **Optimizare:** Folosește optimizatorul `Adam` (`lr=0.001`), funcția de pierdere `SparseCategoricalCrossentropy` și `EarlyStopping` (oprește antrenarea dacă acuratețea pe validare nu crește timp de 8 epoci).
   * **Metrici & Export:** Generează grafice pentru evoluția acurateței/erorii, afișează raportul de clasificare și matricea de confuzie, apoi salvează modelul antrenat în formatul `model_defecte.keras`.

2. **Interfața Grafică pentru Predicții (`GUI`):**
   * Încarcă modelul salvat (`model_defecte.keras`).
   * Permite utilizatorului să selecteze o imagine locală (`.jpg`, `.jpeg`, `.png`) și afișează clasa prezisă alături de procentul de încredere.

### Clasele de defecte recunoscute
Modelul clasifică imaginile în următoarele 6 categorii (specifice setului de date NEU Surface Defect):
* `crazing` (fisuri fine / rețea de crăpături)
* `inclusion` (incluziuni)
* `patches` (pete / zone neuniforme)
* `pitted_surfaces` (suprafețe cu ciupituri / coroziune punctuală)
* `rolled_in_scale` (țunder laminat)
* `scratches` (zgârieturi)

---

## Cerințe și Setare (Setup)

### 1. Cerințe de sistem
* **Python:** versiunea `3.9` – `3.11` (recomandat pentru compatibilitate optimă cu TensorFlow)
* *(Opțional)* Placă video NVIDIA cu drivere CUDA și cuDNN instalate pentru accelerarea antrenării. Timp de antrenare mediu: 30 minute - 1 ora.

### 2. Structura directoarelor
Pentru ca scriptul de antrenare să funcționeze corect, asigură-te că ai folderul cu imaginile organizat pe subfoldere (câte unul pentru fiecare clasă), în același director cu scriptul Python:

```text
folder-proiect/
│
├── main.py                     # Scriptul principal (antrenare + GUI)
├── model_defecte.keras         # Generat automat după antrenare 
└── Metal_Imperfections/        # Setul de date
    ├── crazing/
    ├── inclusion/
    ├── patches/
    ├── pitted_surfaces/
    ├── rolled_in_scale/
    └── scratches/
```
Setul de date preprocesat și aranjat în foldere poate fi obținut [Aici (25MB, Drive)](https://drive.google.com/file/d/19mPy8MfuBJrT_k_FxIozPCgWbUyMuY1x/view?usp=drive_link) .
Un model deja antrenat poate fi obținut [Aici (200MB, Drive)](https://drive.google.com/file/d/1_aeseHMHpOH9lQT0YthwHrKj7HyUirJS/view?usp=sharing) .


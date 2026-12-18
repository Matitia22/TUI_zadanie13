# Zadanie 13 – Predikcia teploty z historických meraní (GRU)

Semestrálny projekt z predmetu Techniky umelej inteligencie.

Z posledných 24 alebo 48 hodín meraní predpovedáme teplotu vzduchu o 6 hodín dopredu (v hodine t+6).
Použili sme rekurentnú sieť GRU v PyTorch a porovnali ju s naivnou predikciou, kde je predpoveď
jednoducho posledná známa teplota.

Autori: Matvii Haidai, Kyrylo Onyshchenko (TUKE, SjF, KPAaM)

Celý kód je v notebooku `zadanie13.ipynb`.

## 1. Stiahnutie

```bat
git clone https://github.com/Matitia22/TUI_zadanie13.git
cd TUI_zadanie13
```

## 2. Inštalácia

Potrebný je Python 3.10 alebo novší a pripojenie na internet. Príkazy sú pre Windows `cmd`,
každý sa spúšťa zvlášť:

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Na systéme Linux alebo macOS sa prostredie aktivuje príkazom `source .venv/bin/activate`.

## 3. Spustenie

```bat
jupyter notebook zadanie13.ipynb
```

V notebooku treba zvoliť *Run All* alebo spúšťať bunky postupne zhora nadol (Shift + Enter).
Poradie je dôležité, pretože bunky na seba nadväzujú. Vo VS Code treba otvoriť notebook a cez
*Select Kernel* vybrať prostredie `.venv`.

Notebook sa dá spustiť aj v Google Colab: *File → Upload notebook*, potom *Runtime → Run all*.

Celý beh trvá na CPU približne 10 minút, najdlhšie trvá bunka `[12]` (trénovanie).

## 4. Bunky notebooku

| Bunky | Čo robia |
|---|---|
| `[1]` | importy, seed, priečinok na grafy |
| `[2]` | stiahnutie a načítanie dát |
| `[3]`–`[4]` | čistenie dát, hodinový priemer, medzery v čase |
| `[5]` | autokorelácia teploty |
| `[6]`–`[7]` | chronologické delenie 70/15/15 a výber platných okien |
| `[8]` | štandardizácia z tréningu, vlastný `Dataset`, `DataLoader` |
| `[9]` | naivná predikcia T(t+6) = T(t) |
| `[10]` | model `PredikciaGRU` (`nn.Module`) |
| `[11]` | vlastná trénovacia a validačná slučka, skoré zastavenie |
| `[12]`–`[13]` | trénovanie troch variantov, krivky učenia |
| `[14]` | výber modelu podľa validácie, metriky na teste |
| `[15]`–`[16]` | súvislý testovací úsek, príklad vstupného okna |
| `[17]`–`[19]` | analýza chýb: chyba podľa zmeny teploty, skutočná vs. predikovaná, 10 najväčších chýb |
| `[20]` | chyba podľa mesiaca a hodiny dňa |

## 5. Dáta

Jena Climate 2009–2016, meteostanica Max Planck Institute for Biogeochemistry v Jene.
CSV: https://storage.googleapis.com/tensorflow/tf-keras-datasets/jena_climate_2009_2016.csv.zip

Notebook si dáta pri prvom spustení stiahne sám do priečinka `data/`, v repozitári nie sú.

## 6. Čo sme robili

1. 10-minútové merania sme zoradili, vyhodili duplicity a chybné hodnoty vetra (−9999). Vietor sme prerobili
   na zložky Wx, Wy.
2. Spravili sme hodinové priemery, vždy z hodiny, ktorá už skončila (t−1 h, t]. Diery v dátach sme nedopĺňali,
   okná s chýbajúcou hodnotou sme vyhodili.
3. Vstup sú hodiny t−L+1 až t (L = 24 alebo 48), cieľ je teplota v hodine t+6.
4. Dáta sme rozdelili podľa času 70 / 15 / 15 % a okno musí celé ležať v jednej časti. Škálovanie sa počíta
   len z tréningu. Všetky modely sa hodnotia na tých istých cieľoch.
5. Model: GRU (1 vrstva, 64 neurónov) + Linear(64, 1), Adam, MSE, skoré zastavenie.
6. Porovnanie: GRU 24 h len s teplotou, GRU 24 h s 9 veličinami, GRU 48 h s 9 veličinami a naivná predikcia.
   Výsledky sú MAE a RMSE v °C.

## 7. Výsledky (testovacia množina)

| Model | Parametre | Val MAE [°C] | Test MAE [°C] | Test RMSE [°C] |
|---|---|---|---|---|
| Naivná T(t) | 0 | 3,25 | 3,02 | 4,01 |
| GRU 24 h (iba T) | 12 929 | 1,71 | 1,61 | 2,09 |
| **GRU 24 h** (vybraný podľa validácie) | 14 465 | 1,28 | **1,24** | **1,64** |
| GRU 48 h | 14 465 | 1,28 | 1,24 | 1,64 |

Najlepší model má na teste o 58,9 % menšiu MAE ako naivná predikcia. Ďalšie veličiny pomáhajú
(1,61 → 1,24 °C), dlhšia história 48 h oproti 24 h takmer nič nezmenila.

## 8. Štruktúra repozitára

- `zadanie13.ipynb` – celý kód s výstupmi
- `requirements.txt` – potrebné knižnice
- `results/*.csv` – metriky a 10 najväčších chýb
- `results/figures/*.png` – 8 grafov (všetky sú v správe, šesť z nich aj v prezentácii)
- `report/sprava_zadanie13.docx`, `report/sprava_zadanie13.pdf` – správa
- `presentation/prezentacia_zadanie13.pptx` – prezentácia s hovoreným textom v poznámkach
- `presentation/osnova.md` – osnova prezentácie a rozdelenie medzi členov dvojice

Pri opakovanom spustení sa súbory v `results/` prepíšu. Seed je nastavený na 42, výsledky by mali vychádzať
rovnako, na GPU sa môžu líšiť v posledných desatinných miestach.

## Riešenie problémov

- **`No module named 'numpy'`** (alebo `pandas`, `torch`) – notebook beží v inom prostredí. Treba vybrať
  kernel z `.venv` a znova spustiť `pip install -r requirements.txt`. Vo VS Code sa dá aj priamo v bunke:
  `%pip install numpy pandas matplotlib torch` a potom *Restart* kernelu.
- **`name 'vysledky' is not defined`** – nebola spustená bunka `[12]` (trénovanie). Treba spustiť *Restart*
  a *Run All* a počkať, kým trénovanie skončí.
- **Chýba `data/jena_climate_2009_2016.csv`** – notebook ho pri spustení sám stiahne. Bez internetu treba
  súbor stiahnuť ručne z odkazu vyššie a rozbaliť do priečinka `data/`.

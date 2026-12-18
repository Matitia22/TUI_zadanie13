# Osnova prezentácie (≈ 9:45 min vrátane ukážky)

Snímky s hovoreným textom v poznámkach: `prezentacia_zadanie13.pptx`.

**Predikcia teploty vzduchu o 6 hodín pomocou siete GRU**
Všetky čísla pochádzajú z `results/` (notebook `zadanie13.ipynb`, seed 42).

Rozdelenie pre dvojicu (približne rovnako): **Člen 1 – Matvii Haidai:** problém, dáta, čistenie, delenie a okná (snímky 1–5) a analýza chýb (snímka 10), spolu ≈ 4:45. **Člen 2 – Kyrylo Onyshchenko:** model, trénovanie, výsledky, testovací úsek (snímky 6–9), záver (snímka 11) a ukážka notebooku, spolu ≈ 5:00.

---

### 1. Predikcia teploty vzduchu o 6 hodín pomocou siete GRU – Člen 1 (Matvii) · 0:20

Dobrý deň. Naša téma je predikcia teploty vzduchu o šesť hodín dopredu z historických meraní meteostanice. Použili sme rekurentnú neurónovú sieť GRU v knižnici PyTorch. Ja predstavím problém, dáta a ich prípravu a potom analýzu chýb. Kolega predstaví model, výsledky, záver a ukážku kódu.

### 2. Z posledného dňa predpovedáme teplotu o 6 hodín – Člen 1 (Matvii) · 0:40

Úloha znie takto: hodina t je posledná hodina, ktorú už poznáme. Sieť dostane merania za posledných 24 hodín, teda hodiny t mínus 23 až t, a má vrátiť jedno číslo, teplotu presne v hodine t plus 6. Nie priemer ďalších hodín, ale jednu konkrétnu hodinu, preto ide o regresiu. Dôležité je, že do vstupu nesmie preniknúť žiadne meranie z budúcnosti. Výsledok porovnávame s naivnou predikciou, ktorá hovorí, že teplota o šesť hodín bude rovnaká ako teraz.

### 3. Jena Climate: 8 rokov meraní každých 10 minút – Člen 1 (Matvii) · 0:55

Použili sme verejný dataset Jena Climate z meteostanice Inštitútu Maxa Plancka v Jene. Má 420 551 záznamov, merania sú každých desať minút od roku 2009 do 2016 a obsahuje 14 veličín. Zobrali sme teplotu, tlak, vlhkosť a vietor, ostatné stĺpce sa dajú väčšinou z nich vypočítať. Pridali sme aj hodinu dňa a deň v roku ako sínus a kosínus, spolu je to 9 vstupov. Graf vpravo je autokorelácia: ukazuje, ako veľmi sa teplota podobá sama sebe o k hodín neskôr. Okolo 24 hodín je znova vrchol, to je denný cyklus. Preto sieti dávame posledný deň a skúšali sme aj dva dni.

### 4. Dáta sme vyčistili a urobili hodinové priemery – Člen 1 (Matvii) · 0:50

Pred trénovaním sme dáta skontrolovali. 327 záznamov bolo v súbore dvakrát, tie sme odstránili. 18 hodnôt rýchlosti vetra bolo mínus 9999, to je chyba merania, tak sme ich brali ako chýbajúce. Smer vetra sa nedá priemerovať, lebo 359 a 1 stupeň je takmer to isté, preto sme vietor prerobili na zložky Wx a Wy. Hodinový priemer robíme vždy len z hodiny, ktorá už skončila. Vyšlo 70 128 hodín. V 88 z nich nebolo meranie, sú to dve diery, 15 a 73 hodín. Nedopĺňali sme ich, okná, ktoré ich zasiahnu, sme vyhodili.

### 5. Dáta delíme podľa času, okno celé v jednej časti – Člen 1 (Matvii) · 1:00

Hodinové dáta sme rozdelili podľa času: prvých 70 percent na tréning, ďalších 15 na validáciu a posledných 15 na test. Nemiešali sme ich, lebo pri časovom rade by sa sieť inak učila z budúcnosti. Okno zaradíme do časti len vtedy, keď v nej leží celý vstup aj cieľ. Priemer a smerodajnú odchýlku na škálovanie počítame iba z trénovacích dát. Ciele sme vyberali podľa 48-hodinového okna, aby sa všetky modely aj naivná predikcia hodnotili na úplne rovnakých hodinách. Vyšlo 49 036 trénovacích, 10 348 validačných a 10 341 testovacích okien. Jedna dávka má tvar 256 okien krát 24 hodín krát 9 veličín. Teraz odovzdávam slovo kolegovi.

### 6. Model: jedna vrstva GRU a lineárny výstup – Člen 2 (Kyrylo) · 0:50

Model sme spravili v PyTorch ako triedu z nn.Module. Okno 24 hodín s deviatimi veličinami ide do jednej vrstvy GRU so 64 neurónmi. GRU má brány, ktoré rozhodujú, čo si z minulosti ponechať a čo zabudnúť, preto si pamätá dlhšie sekvencie ako obyčajná RNN. Posledný skrytý stav ide do lineárnej vrstvy, ktorá vráti jedno číslo, teplotu o šesť hodín. Je to regresia, takže na výstupe nie je aktivácia a strata je MSE. Model má 14 465 parametrov. Dataset, DataLoader aj trénovaciu slučku sme napísali sami.

### 7. Tri pokusy, učenie so skorým zastavením – Člen 2 (Kyrylo) · 0:45

Porovnávali sme tri siete a vždy sme menili len jednu vec. Prvá dostane len teplotu, druhá všetkých deväť veličín, tretia je rovnaká ako druhá, ale pozerá sa 48 hodín dozadu. Trénovali sme optimalizátorom Adam, dávka 256 okien, najviac 40 epoch. Ak sa validačná chyba šesť epoch nezlepšila, učenie sme zastavili a vrátili váhy z najlepšej epochy, to je krúžok v grafe. Trénovacia aj validačná chyba klesajú spolu, sieť sa výrazne nepreučila. Krivky pre 24 a 48 hodín sa takmer prekrývajú. Test sme pri učení vôbec nepoužili.

### 8. GRU má o 59 % menšiu chybu ako naivná predikcia – Člen 2 (Kyrylo) · 1:00

Toto sú výsledky na testovacích dátach, chyby sú v stupňoch Celzia po prepočte späť zo škálovaných hodnôt. Naivná predikcia sa mýli v priemere o 3,02 stupňa. Najlepšia sieť, GRU s 24 hodinami a všetkými veličinami, má priemernú chybu 1,24 stupňa, to je o 59 percent menej. Vybrali sme ju podľa validácie, nie podľa testu. Keď sieť dostane len teplotu, chyba je 1,61, takže tlak, vlhkosť, vietor a čas pomáhajú. Dlhšia história 48 hodín výsledok takmer nezmenila, stačí posledný deň. Sieť je bližšie ku skutočnosti ako naivná predikcia v troch štvrtinách prípadov.

### 9. Sieť predvída denný cyklus, naivná predikcia mešká – Člen 2 (Kyrylo) · 0:45

Na grafe je dva týždne z testu za sebou. Čierna je skutočná teplota, modrá predikcia siete a oranžová naivná predikcia. Naivná predikcia je vlastne skutočná krivka posunutá o šesť hodín, preto v dennom cykle stále mešká. Sieť si denný cyklus naučila a vrcholy a minimá zachytí v správnom čase. Na tomto úseku mala sieť chybu 1,56 stupňa a naivná 4,40. Ako príklad jedného konkrétneho okna: cieľ bol 13,8 stupňa, sieť povedala 11,1 a naivná 9,1. Celé okno je v notebooku. Analýzu chýb predstaví kolega.

### 10. Najviac sa mýli pri náhlej zmene počasia – Člen 1 (Matvii) · 1:00

Testovacie okná sme rozdelili podľa toho, o koľko sa teplota za šesť hodín skutočne zmenila. Keď sa takmer nemení, naivná predikcia je trochu lepšia, čo je logické. Čím rýchlejšia zmena, tým väčšia chyba siete, ale rastie pomaly: pri zmene nad 6 stupňov má sieť 1,51 a naivná 8,27 stupňa. Najväčšie chyby sú v lete napoludnie. Napríklad 21. júla 2016 sieť podľa denného cyklu čakala teplý deň okolo 30 stupňov, ale teplota ostala okolo 19, pravdepodobne pre oblačnosť alebo dážď. Takú zmenu počasia sa z minulých meraní jednej stanice nedá vopred vidieť. Záver a ukážku kódu predstaví kolega.

### 11. Záver – Člen 2 (Kyrylo) · 0:40

Na záver: sieť GRU znížila priemernú chybu predikcie o šesť hodín z 3,02 na 1,24 stupňa. Ďalšie meteorologické veličiny pomáhajú, dlhšia história už nie. Model sme vyberali len podľa validácie a test sme otvorili až na konci. Hlavné obmedzenie je, že máme dáta len z jednej stanice a sieť nevie predvídať náhle zmeny počasia. Pomôcť by mohli dáta zo susedných staníc alebo o oblačnosti. Celý kód je v notebooku na GitHube, teraz ho krátko ukážeme. Ďakujeme za pozornosť.

---

**Ukážka funkčnosti (Člen 2, po snímke 11):** otvoriť `zadanie13.ipynb`, ukázať bunky [8] (Dataset), [10]–[11] (model a slučky), [14] (tabuľka výsledkov) a [15] (graf). Notebook má uložené výstupy, takže netreba čakať na trénovanie. Ak chce vyučujúci vidieť beh, spustiť bunky [1]–[9] (trvá pár sekúnd).
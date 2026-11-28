# MNIST sulla NPU della STM32N6570-DK

Demo del seminario *AI and embedded systems* (Politecnico di Bari).

Si disegna una cifra col dito sul touchscreen della **STM32N6570-DK**. Una piccola CNN quantizzata
int8 la riconosce, a scelta sulla **NPU Neural-ART** o sulla **CPU Cortex-M55**, e a schermo
compaiono cifra, probabilità e tempo di inferenza. Una volta scritto in flash, il firmware parte
da solo all'accensione, senza PC.

```
training/   addestramento e quantizzazione int8 della rete (Python, TensorFlow)
firmware/   firmware per la scheda: applicazione, rete compilata per NPU e CPU, bootloader, script di flash
```

> **Per mettere la demo sulla scheda bastano i passi 1–4.** La rete è già addestrata e già
> compilata per la scheda: training e ricompilazione del modello sono opzionali (sezione finale).

Tutti i comandi sono per **Windows / PowerShell**, da lanciare nella cartella `firmware\`.

---

## 1. Installare gli strumenti

| Strumento | Versione usata | A cosa serve | Percorso di default atteso |
|---|---|---|---|
| [STM32CubeIDE](https://www.st.com/en/development-tools/stm32cubeide.html) | 2.2.0 | compilatore `arm-none-eabi-gcc`, `make`, GDB server ST-LINK | `C:\ST\STM32CubeIDE_2.2.0` |
| [STM32CubeN6](https://www.st.com/en/embedded-software/stm32cuben6.html) | V1.4.1 | HAL, CMSIS, BSP della scheda, ExtMem Manager | `C:\Users\<utente>\STM32Cube\Repository\STM32Cube_FW_N6_V1.4.1` |
| [ST Edge AI Core](https://www.st.com/en/development-tools/stedgeai-core.html) | 4.0.1 | runtime della NPU (`ll_aton`) e librerie della rete CPU | `C:\ST\STEdgeAI\4.0` |
| [STM32CubeProgrammer](https://www.st.com/en/development-tools/stm32cubeprog.html) | recente | firma delle immagini e scrittura della flash esterna | `C:\Program Files\STMicroelectronics\STM32Cube\STM32CubeProgrammer` |

STM32CubeN6 si può scaricare anche da STM32CubeIDE (*Help → Manage Embedded Software Packages*):
finisce nel percorso indicato sopra.

**Percorsi.** Il `Makefile` ha come default i percorsi del PC dell'autore. Prima di compilare,
in ogni nuova finestra PowerShell, imposta i tuoi (usa le barre `/`):
```powershell
$env:N6_FW    = "C:/Users/<utente>/STM32Cube/Repository/STM32Cube_FW_N6_V1.4.1"
$env:STEDGEAI = "C:/ST/STEdgeAI/4.0"
```
Se STM32CubeIDE o STM32CubeProgrammer sono installati altrove, correggi le righe `$ide = ...` e
`$prog = ...` all'inizio di `build.ps1`, `load.ps1` e `deploy_flash.ps1`.

Se PowerShell blocca gli script: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

## 2. Collegare la scheda

1. Cavo USB-C dal PC al connettore **STLINK (CN6)** della STM32N6570-DK.
2. Metti la scheda in **modalità sviluppo**: switch **BOOT1 a destra**, poi stacca e riattacca il cavo.

## 3. Scrivere il firmware nella flash della scheda

```powershell
cd firmware
.\deploy_flash.ps1
```
Lo script fa tutto da solo:
1. compila il **bootloader FSBL** (`fsbl\`) e l'**applicazione** (`make FLASH_BOOT=1`);
2. firma le due immagini con `STM32_SigningTool_CLI`;
3. le scrive nella flash esterna con `STM32_Programmer_CLI`: FSBL a `0x70000000`, applicazione a `0x70100000`.

Il bootloader cambia di rado: le volte successive basta `.\deploy_flash.ps1 -SkipFsbl`.

## 4. Avviare la demo

1. Switch **BOOT0 e BOOT1 entrambi a sinistra** (avvio da flash).
2. **Stacca e riattacca l'alimentazione** (il solo tasto RESET non basta).
3. La demo parte: disegna una cifra sul touchscreen e scegli se eseguire la rete su NPU o CPU.

---

## In alternativa: prova veloce in RAM

Utile mentre si modifica il codice: non tocca la flash, ma il programma si perde a ogni reset.
```powershell
cd firmware
.\build.ps1            # compila build\mnist_stm32.elf   (.\build.ps1 clean per pulire)
.\load.ps1             # con BOOT1 a destra: carica l'ELF in RAM e lo avvia
```

## Se qualcosa non va

| Problema | Cosa controllare |
|---|---|
| La build non trova file `stm32n6xx_hal...` o `ll_aton...` | `$env:N6_FW` e `$env:STEDGEAI` (passo 1) |
| `Get-ChildItem` non trova il compilatore | la riga `$ide = ...` negli script |
| Il flash non si connette | BOOT1 a destra e scheda riaccesa prima di lanciare lo script; cavo su STLINK (CN6) |
| Dopo il flash la scheda non parte | BOOT0 e BOOT1 a sinistra e alimentazione staccata del tutto |

Il bootloader è compilato con `NO_OTP_FUSE`: non brucia i fusibili OTP della flash (sarebbe
irreversibile). L'unica conseguenza è un avvio un po' più lento.

---

## Opzionale: rifare training e compilazione della rete

### Training e quantizzazione (`training\`)
```powershell
cd training
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train.py --epochs 30
```
- **Rete:** 3 × [Conv 3×3 (16/32/64) + BatchNorm + ReLU + MaxPool] → Dense 64 → Dense 10 softmax,
  61.210 parametri, solo layer supportati dalla NPU.
- **Training:** MNIST (scaricato in `training\data\`), augmentation con rotazione, traslazione e zoom
  per reggere le cifre disegnate a mano.
- **Quantizzazione:** post-training int8 con 1000 immagini di calibrazione. Accuracy sul test
  98,67% in float → **98,63% in int8**.
- **Output** in `training\models\`: `mnist_cnn_int8.tflite` (il modello per la scheda),
  `test_samples.h` (10 cifre di prova, incluse dal firmware), `model_summary.txt` (layer e accuracy),
  `training_curves.png` (curve di loss e accuracy). Solo i primi due sono versionati.
- **Input/output del modello:** `uint8 [1,28,28,1]` con sfondo nero (0) e tratto bianco (255);
  `float32 [1,10]`. Il firmware ritaglia il tratto, lo porta a 20×20 e lo centra in 28×28, come in MNIST.

### Compilazione per NPU e CPU con ST Edge AI Core (`firmware\`)
```powershell
cd firmware
$ST = "C:\ST\STEdgeAI\4.0"
# rete per la NPU, profilo con soli memorie interne
& "$ST\Utilities\windows\stedgeai.exe" generate --model ..\training\models\mnist_cnn_int8.tflite --target stm32n6 `
  --st-neural-art "internal-memories-only--default@$ST\Utilities\windows\targets\stm32\resources\NPU\STM32N6xx\neural_art.json" `
  --name network --c-api st-ai --workspace ai_workspace --output ai_model
# stessa rete per la CPU
& "$ST\Utilities\windows\stedgeai.exe" generate --model ..\training\models\mnist_cnn_int8.tflite --target stm32n6 `
  --name network_cpu --c-api st-ai --workspace ws_cpu --output ai_model_cpu
# converte i pesi NPU (ai_model\network_atonbuf.AXISRAM5.raw, generato sopra) in un array C
py -3.10 tools\gen_weights.py
```
I pesi della NPU vanno nella AXISRAM5 (`0x342E0000`), che è spenta al reset: per questo
`tools\gen_weights.py` li mette in `Src\network_weights.c` e il firmware li copia lì all'avvio (`nn_init()`).
Poi si riparte dal passo 3.

---

## Struttura del firmware
```
firmware/
  Src/, Inc/            applicazione: main, preprocessing (digit_preprocess), inferenza (digit_nn),
                        pesi NPU (network_weights.c, generato), configurazione HAL e touch
  ai_model/             rete compilata per la NPU (generata da ST Edge AI Core)
  ai_model_cpu/         rete compilata per la CPU (generata da ST Edge AI Core)
  fsbl/                 First Stage Boot Loader: copia l'applicazione dalla flash esterna in RAM e la avvia
  tools/gen_weights.py  pesi .raw della NPU → Src/network_weights.c
  Makefile              build (FLASH_BOOT=1 per la variante da flash)
  build.ps1  load.ps1  deploy_flash.ps1
  STM32N657xx_axisram.ld  STM32N657xx_flash_boot.ld  startup_stm32n657xx.s
```

## Licenze
Il codice in `firmware/ai_model/` e `firmware/ai_model_cpu/` è generato da ST Edge AI Core ed è
soggetto alla licenza ST nel rispettivo `LICENSE.txt`. HAL, CMSIS, BSP e runtime ST non sono
inclusi e vanno installati come al passo 1.

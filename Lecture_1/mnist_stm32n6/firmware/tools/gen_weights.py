"""
Converte i file network_atonbuf.<MEM>.raw generati da stedgeai in array C.

Il modello e' generato col profilo "internal-memories-only": i pesi devono
trovarsi nella RAM dell'NPU (es. AXISRAM5 @ 0x342E0000) al momento
dell'inferenza. Quella RAM e' spenta al reset, quindi il debugger non puo'
caricarci nulla: il firmware copia questi array all'indirizzo giusto all'avvio
(vedi nn_init() in Src/digit_nn.c).

Uso:  python tools/gen_weights.py      (da firmware/)
"""
import glob
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
FW = os.path.dirname(HERE)
AI = os.path.join(FW, "ai_model")
OUT = os.path.join(FW, "Src", "network_weights.c")

network_c = open(os.path.join(AI, "network.c"), encoding="utf-8").read()

blobs = []
for raw in sorted(glob.glob(os.path.join(AI, "network_atonbuf.*.raw"))):
    mem = raw.split(".")[-2]  # es. AXISRAM5
    m = re.search(r"file postfix=%s .*?offset=(0x[0-9a-fA-F]+)" % re.escape(mem), network_c)
    if not m:
        raise SystemExit(f"Indirizzo di {mem} non trovato in network.c")
    blobs.append((mem, int(m.group(1), 16), open(raw, "rb").read()))

with open(OUT, "w", newline="\n") as f:
    f.write("/* Generato da tools/gen_weights.py - NON modificare a mano */\n")
    f.write('#include "network_weights.h"\n\n')
    for mem, addr, data in blobs:
        f.write(f"/* {mem}: {len(data)} byte da copiare a 0x{addr:08X} */\n")
        f.write(f"static const uint8_t weights_{mem}[{len(data)}] __attribute__((aligned(32))) = {{\n")
        for i in range(0, len(data), 24):
            f.write("  " + ", ".join(f"0x{b:02X}" for b in data[i:i + 24]) + ",\n")
        f.write("};\n\n")
    f.write("const network_weights_blob_t network_weights_blobs[] = {\n")
    for mem, addr, data in blobs:
        f.write(f"  {{ \"{mem}\", 0x{addr:08X}UL, weights_{mem}, sizeof(weights_{mem}) }},\n")
    f.write("};\n")
    f.write(f"const uint32_t network_weights_blobs_count = {len(blobs)}U;\n")

for mem, addr, data in blobs:
    print(f"{mem}: {len(data)} B -> 0x{addr:08X}")
print("Scritto", OUT)

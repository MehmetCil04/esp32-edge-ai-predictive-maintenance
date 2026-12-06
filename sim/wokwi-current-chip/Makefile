# Wokwi custom chip derlemesi (WASI SDK clang -> wasm32)
# Onceki wokwi-pzem-004t projesindeki akisin aynisi.
#
# Kullanim:
#   make            # chip.wasm uretir
#   WASI_SDK=/path/to/wasi-sdk make
#
# wokwi-api.h ve baglama scripti icin: https://github.com/wokwi/wokwi-chip-sdk

WASI_SDK ?= /opt/wasi-sdk
CC := $(WASI_SDK)/bin/clang

CFLAGS := --target=wasm32-unknown-wasi -nostartfiles -Wl,--import-memory \
          -Wl,--export-table -Wl,--no-entry -Wl,--export=chip_init \
          -Wl,--export=__heap_base -O2 -Iinclude

chip.wasm: chip.c
	$(CC) $(CFLAGS) -o $@ $<

clean:
	rm -f chip.wasm

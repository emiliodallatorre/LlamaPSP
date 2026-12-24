# Host build and tests.
CC ?= cc
CFLAGS ?= -O3 -march=native
WARN = -std=c99 -Wall -Wextra -Wshadow -Wconversion \
       -Wdouble-promotion -Werror
ENGINE = $(wildcard src/engine/*.c)
HEADERS = $(wildcard src/engine/*.h)
B = build/host

.PHONY: all test psp clean
all: $(B)/llamapsp $(B)/liblpsp.so

$(B)/llamapsp: src/host/main.c $(ENGINE) $(HEADERS)
	@mkdir -p $(B)
	$(CC) $(WARN) $(CFLAGS) -Isrc/engine -o $@ src/host/main.c $(ENGINE) -lm

$(B)/liblpsp.so: $(ENGINE) $(HEADERS)
	@mkdir -p $(B)
	$(CC) $(WARN) $(CFLAGS) -fPIC -shared -Isrc/engine -o $@ $(ENGINE) -lm

models/stories260K.lpsp: tools/convert.py tools/fetch_model.sh
	tools/fetch_model.sh stories260K

test: all models/stories260K.lpsp
	python3 -m pytest -q tests

# Needs the pspdev toolchain on the PATH.
VERSION ?= dev
psp:
	psp-cmake -S src/psp -B build/psp -DCMAKE_BUILD_TYPE=Release \
		-DAPP_VERSION=$(VERSION)
	cmake --build build/psp

clean:
	rm -rf build

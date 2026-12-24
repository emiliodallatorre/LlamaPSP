# LlamaPSP

A small language model writing children's stories on a Sony PSP. It runs
entirely on the console: 15 million parameters, a 333 MHz MIPS processor and no
network.

![LlamaPSP](src/psp/icon.png)

## Playing with it

You need a PSP with 64 MB of RAM (a 2000, 3000, Go or Street) running custom
firmware.

1. Download `LlamaPSP.zip` from the
   [latest release](https://github.com/emiliodallatorre/LlamaPSP/releases/latest).
2. Copy the `LlamaPSP` folder inside it to `/PSP/GAME/` on the Memory Stick.
3. Start LlamaPSP from the Game menu.

Pick an opening or write your own, choose a mood with left and right, and press
X. The speed is shown at the bottom of the page while the story is being written.

SELECT in the menu runs a benchmark. Its results, and the speed of every story,
are added to `benchmark.txt` in the `LlamaPSP` folder.

The model was trained only on short stories for small children. It can't chat or
answer questions, and its plots are not always sound.

## How it works

- **Model:** [TinyStories 15M](https://huggingface.co/karpathy/tinyllamas) from
  [llama2.c](https://github.com/karpathy/llama2.c), a Llama-architecture network
  with 6 layers and a context of 256 tokens.
- **Weights:** 8-bit integers with one scale per matrix row, which takes the
  model from 61 MB to 16 MB.
- **Speed:** nearly all the work is multiplying matrices. The PSP's vector unit
  (VFPU) multiplies a 4x4 matrix by a vector in a single instruction, so the
  weights are stored as 4x4 blocks in the order it wants to read them.

## Building

You need Python 3 with numpy, a C compiler, and for the PSP version the
[pspdev](https://github.com/pspdev/pspdev) toolchain.

Run it on a computer:

```sh
make
tools/fetch_model.sh stories15M
build/host/llamapsp models/stories15M.lpsp -p "The little dragon"
```

Build for the PSP, giving a folder that is ready to copy to the console:

```sh
make psp
cp models/stories15M.lpsp build/psp/LlamaPSP/model.lpsp
```

Run the tests:

```sh
pip install numpy pytest
make test
```

GitHub Actions also builds the PSP version and runs a self-test inside the
[PPSSPP](https://www.ppsspp.org) emulator, checking that the vector code agrees
with the portable code and that the PSP writes the same story as a computer.

## Releases

Every push to `main` that passes the tests is published as a new release. The
version comes from the [Conventional Commits](https://www.conventionalcommits.org/)
since the last one: `feat` raises the minor version, a breaking change the major
version (the minor one before 1.0.0), and anything else the patch version.

## License

MIT. The model architecture, tokenizer format and TinyStories checkpoints come
from Andrej Karpathy's llama2.c, also under the MIT license.

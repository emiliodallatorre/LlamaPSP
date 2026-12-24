# LlamaPSP

Watch a language model think, on a Sony PSP. Ask it something, and see the words
it considers, what it pays attention to and how its answer takes shape layer by
layer. Then stop it, and put other words in its mouth.

It runs entirely on the console: 30 million parameters, a 333 MHz MIPS processor
and no network.

![A conversation in LlamaPSP](docs/screenshot.png)

Nothing on screen is made up. Even the code rain is the model: 16 rows for its 16
layers, 48 columns, and each glyph is a group of 24 neurons, as bright as they
are active.

## Playing with it

You need a PSP with 64 MB of RAM (a 2000, 3000, Go or Street) running custom
firmware.

1. Download `LlamaPSP.zip` from the
   [latest release](https://github.com/emiliodallatorre/LlamaPSP/releases/latest).
2. Copy the `LlamaPSP` folder inside it to `/PSP/GAME/` on the Memory Stick,
   replacing any older version.
3. Start LlamaPSP from the Game menu, and pick a question or type your own.

The text glows where the model is looking. L and R change the view:

| View | What it shows |
|---|---|
| Next word | The eight likeliest next words. White is the one it picked. |
| Layer by layer | The word it would say if it stopped thinking at each layer. The first layers mostly echo the last word. This view makes the model slower. |
| Looking at | The words it paid the most attention to. |
| Signal | The whole screen is the neurons, updated as the signal passes from the first layer (top) to the last. |

| Button | While it talks | While it is paused |
|---|---|---|
| X | Pause | Say the highlighted word |
| Up, down | | Highlight another word |
| Left | | Take the last word back |
| Right | | Let it say one word |
| Triangle | Pause | Let it talk |
| Square | | Reply |
| Circle | Leave | Leave |
| Stick left, right | Heat | Heat |
| Stick up, down | Scroll | Scroll |

Words you forced on it are amber. Heat is how adventurous it is: at 0 it always
says the likeliest word, and well above 1 it falls apart.

SELECT in the menu measures the speed. The results, and the speed of every
conversation, are added to `benchmark.txt` in the `LlamaPSP` folder. Words written
in the layer by layer view don't count.

The model is tiny, and wrong about most things. That is part of the fun, but
don't believe it.

## How it works

- **Model:** [Veyra2 Mango 30M](https://huggingface.co/veyra-ai/Veyra2-Mango-30M-Instruct),
  a chat model with the Llama architecture and 16 layers. A conversation can be up
  to 768 tokens long.
- **Weights:** 8-bit integers with one scale per matrix row, which takes the
  model from 123 MB to 31 MB.
- **Speed:** nearly all the work is multiplying matrices. The PSP's vector unit
  (VFPU) multiplies a 4x4 matrix by a vector in a single instruction, so the
  weights are stored as 4x4 blocks in the order it wants to read them.
- **Layer by layer:** the model's last step, which turns its state into word
  scores, is applied to the state after every layer. This is known as a
  [logit lens](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens).
- **Attention:** averaged over all heads and layers, leaving out the invisible
  tokens of the chat format.

## Building

You need Python 3 with numpy, a C compiler, and for the PSP version the
[pspdev](https://github.com/pspdev/pspdev) toolchain.

Run it on a computer:

```sh
make
tools/fetch_model.sh
build/host/llamapsp models/mango30M.lpsp -p "What is the capital of Italy?"
```

Build for the PSP, giving a folder that is ready to copy to the console:

```sh
make psp
cp models/mango30M.lpsp build/psp/LlamaPSP/model.lpsp
```

Run the tests:

```sh
pip install numpy pytest "tokenizers<1"
make test
```

They check the engine, and the inner states it reports, against a separate
implementation in Python. GitHub Actions also builds the PSP version and runs a
self-test inside the [PPSSPP](https://www.ppsspp.org) emulator, checking that the
vector code agrees with the portable code and that the PSP gives the same answer
as a computer.

## Releases

Every push to `main` that passes the tests is published as a new release. The
version comes from the [Conventional Commits](https://www.conventionalcommits.org/)
since the last one: `feat` raises the minor version, a breaking change the major
version (the minor one before 1.0.0), and anything else the patch version.

## License

MIT for LlamaPSP itself. The model and fonts have their own licenses, listed in
[licenses](licenses/README.md).

# LlamaPSP

Watch a language model think, on a Sony PSP. Ask it something, and see the words
it considers, what it pays attention to and how its answer takes shape layer by
layer. Then stop it, and put other words in its mouth.

It runs entirely on the console: 30 million parameters, a 333 MHz MIPS processor
and no network.

![A conversation in LlamaPSP](docs/screenshot.png)

Nothing on screen is made up: every number and highlight comes from inside the
model.

## Playing with it

You need a PSP with 64 MB of RAM (a 2000, 3000, Go or Street) running custom
firmware.

1. Download `LlamaPSP.zip` from the
   [latest release](https://github.com/emiliodallatorre/LlamaPSP/releases/latest)
2. Copy the `LlamaPSP` folder inside it to `/PSP/GAME/` on the Memory Stick,
   replacing any older version
3. Start LlamaPSP from the Game menu, and pick a question or type your own

Its answer is typed out with a chirp for every letter: the surer the model is of a
word, the higher the pitch. The text glows where the model is looking. L and R change the view:

| View | What it shows |
|---|---|
| Next word | The eight likeliest next words. White is the one it picked. |
| Layer by layer | The word it would say if it stopped thinking at each layer. The first layers mostly echo the last word. This view makes the model slower. |
| Looking at | The words it paid the most attention to. |
| Signal | The neurons, updated as the signal passes from the first layer (top row) to the last. Each glyph is a group of 24, as bright as they are active. |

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
  to 768 tokens long
- **Weights:** 8-bit integers with one scale per matrix row, which takes the
  model from 123 MB to 31 MB
- **Layer by layer:** the model's last step, which turns its state into word
  scores, is applied to the state after every layer. This is known as a
  [logit lens](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens)
- **Attention:** averaged over all heads and layers, leaving out the invisible
  tokens of the chat format

## Making a PSP do it

The PSP came out in 2004 and has nothing made for neural networks. What it does
have is a vector unit meant for 3D games, and that is what runs the model:

| Part of the PSP | What it is | What LlamaPSP does with it |
|---|---|---|
| CPU | A MIPS core at up to 333 MHz | Runs everything else: the tokenizer, the logic and the interface |
| VFPU | A vector unit inside the CPU, with 128 registers that work as eight 4x4 matrices | **Runs the model:** the matrix products, the attention and the activation functions |
| Graphics chip | Draws triangles and textures, and has 2 MB of video memory | Draws the text and the glow, so the CPU doesn't have to |
| Media Engine | A second MIPS core for video and sound, without a VFPU | Nothing yet |
| Memory | 64 MB on the later models, part of it kept by the system | Holds the 31 MB model and 13 MB for the conversation |

For every token, the model multiplies its state by about 30 million weights. Three
things make that bearable:

- **One instruction, 16 weights:** the VFPU multiplies a 4x4 matrix by a vector
  with a single instruction. The weights are stored as 4x4 blocks in exactly the
  order it reads them, 64 at a time, which is also one line of the CPU's cache
- **Small weights:** the VFPU calculates with 32-bit numbers, but reading those from
  memory would take four times as long and they wouldn't fit. They are stored as
  8 bits, and the VFPU itself expands them just before use
- **Full speed:** the app asks for 333 MHz

So it does run on the CPU chip, but not as ordinary CPU code. The graphics chip
can't help with the model, since it can only draw. The result is about 4 tokens
per second on a real PSP, or some 120 million weights per second.

The code is in [kernels_vfpu.c](src/psp/kernels_vfpu.c), with the plain C version
in [kernels.c](src/engine/kernels.c). SELECT in the app's menu times one against the
other on your own console.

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

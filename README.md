# LlamaPSP

Watch a language model think, on a Sony PSP. Ask it something, and see the words
it considers, what it pays attention to and how its answer takes shape layer by
layer. Then stop it, and put other words in its mouth.

It runs entirely on the console, with no network: a Llama model with 30 million
parameters, on a 333 MHz handheld that first came out in 2004. The PSP's vector
unit, made for 3D games, does the heavy lifting at about 4 tokens per second.

![A conversation in LlamaPSP](docs/screenshot.png)

Nothing on screen is made up: every number and highlight comes from inside the
model. How it works: [the model](#the-model) and
[the VFPU](#the-vfpu-a-2004-vector-unit-doing-2020s-work).

## Playing with it

You need a PSP with 64 MB of RAM (a 2000, 3000, Go or Street) running custom
firmware.

1. Download `LlamaPSP.zip` from the
   [latest release](https://github.com/emiliodallatorre/LlamaPSP/releases/latest)
2. Copy the `LlamaPSP` folder inside it to `/PSP/GAME/` on the Memory Stick,
   replacing any older version
3. Start LlamaPSP from the Game menu, and pick a question or type your own

Its answer is typed out with a chirp for every letter: the surer the model is of a
word, the higher the pitch. The text glows where the model is looking.

L and R change the view:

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

## The model

LlamaPSP runs
[Veyra2 Mango 30M Instruct](https://huggingface.co/veyra-ai/Veyra2-Mango-30M-Instruct),
made by Veyra AI. It is a real chat model, trained on 30 billion tokens and then
tuned to follow instructions, and it has the same architecture as Meta's Llama
models. It is just very, very small:

| | |
|---|---|
| Parameters | 30.7 million |
| Layers | 16 |
| Width | 384 numbers per token, 1152 inside the feed-forward blocks |
| Attention | 6 heads that share 2 sets of keys and values |
| Vocabulary | 8192 tokens |
| Memory of a conversation | 768 tokens in LlamaPSP |

All the pieces of a modern language model are there: rotary position embeddings,
grouped-query attention, SwiGLU feed-forward blocks, RMSNorm and a key-value cache.
The engine that runs them is written from scratch in C99, without any machine
learning library. It has its own tokenizer, sampler and model format.

**Fitting it in 64 MB.** At full precision the weights take 123 MB, twice the
memory of the whole console. LlamaPSP stores them as 8-bit integers, with one scale
for each row of a matrix, which brings them down to 31 MB. The key-value cache takes
another 13 MB. It would be 38 MB if every attention head had its own keys and
values, and then the model wouldn't fit.

**Looking inside it.** The views aren't animations, but the model's own numbers:

- **Layer by layer** is a
  [logit lens](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens):
  the model's last step, which turns its state into word scores, is applied to the
  state after every layer
- **Looking at** is the attention, averaged over all heads and layers, leaving out
  the invisible tokens of the chat format
- **Signal** is the activations inside the feed-forward blocks

## The VFPU: a 2004 vector unit doing 2020s work

The PSP came out in 2004 and has nothing made for neural networks. What it does
have is the VFPU, a vector unit inside the CPU that was meant for 3D games. Games
use it to multiply 4x4 matrices by vectors, to move and turn their 3D models. A
language model also spends nearly all its time multiplying matrices by vectors. The
matrices are just bigger, so LlamaPSP cuts them into 4x4 blocks.

| Part of the PSP | What it is | What LlamaPSP does with it |
|---|---|---|
| CPU | A MIPS core at up to 333 MHz | Runs everything else: the tokenizer, the logic and the interface |
| **VFPU** | A vector unit inside the CPU, with 128 registers that work as eight 4x4 matrices | **Runs the model:** the matrix products, the attention and the activation functions |
| Graphics chip | Draws triangles and textures, and has 2 MB of video memory | Draws the text and the glow, so the CPU doesn't have to |
| Media Engine | A second MIPS core for video and sound, without a VFPU | Nothing yet |
| Memory | 64 MB on the later models, part of it kept by the system | Holds the model and the conversation |

Every token takes 30.7 million multiplications and additions: 69% in the
feed-forward blocks, 21% in the attention's matrices and 10% in choosing the next
word. In essence, this is how 16 of them
are done, in hand-written VFPU assembly:

```asm
lv.q    C600, 0(w)          # load 16 weights of 8 bits
vc2i.s  C000, S600          # spread the first 4 out to 32-bit integers...
vi2f.q  C000, C000, 24      # ...and turn them into floats
                            # (the same again for the other 12)
vtfm4.q C500, E000, C400    # multiply the 4x4 block by 4 inputs
vadd.q  C700, C700, C500    # add to the 4 outputs
```

- **One instruction, 28 operations:** `vtfm4.q` does 16 multiplications and 12
  additions, and the next one can start 4 cycles later. At 333 MHz that is a peak
  of 2.3 billion operations per second, on a handheld console
- **Weights in reading order:** they are stored as 4x4 blocks, in exactly the order
  the VFPU wants them. Each block is loaded sideways, and the VFPU can read its
  registers by row or by column, so turning it costs nothing
- **Unpacking on the VFPU:** weights stay at 8 bits in memory, and only become
  floats inside the registers, just before they are used
- **Little waiting:** instructions take 3 to 10 cycles to give a result, so the loop
  works on four blocks at once and fills the gaps with useful work. That makes 64
  weights per round, which is also exactly one line of the CPU's cache
- **Exponentials in hardware:** softmax and SiLU need a lot of them, and the VFPU
  has an instruction that calculates four powers of 2 at a time

The result is **about 4 tokens per second on a real PSP**, or some 120 million
weights per second.

Going by the instruction timings in the
[VFPU documentation](https://pspdev.github.io/vfpu-docs/), 64 weights should take
about 70 cycles, close to the 64 that these instructions need at the very least. In
practice, a whole token works out at about 170 cycles for every 64 weights. Most of
the difference is probably spent waiting for memory, since all 31 MB have to be
read again for every token.

The code is in [kernels_vfpu.c](src/psp/kernels_vfpu.c), and the same thing in plain
C is in [kernels.c](src/engine/kernels.c). SELECT in the app's menu times one against
the other on your own console.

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

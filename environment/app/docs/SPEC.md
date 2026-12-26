# What does this chip do?

A chip was taken apart, layer by layer, and photographed under a microscope after every step. The program gets the
photographs, the names of the pads and a list of input signals. It says what the chip answers.

The chips are small: between 500 and 1,800 transistors, digital CMOS with one clock. They come from different makers, each
with its own cells.

## 1. How the chips are made

**The grid.** Everything lies on one square grid, the same for all layers. Its step is between 0.75 and 0.9 µm, and does not
change within a chip. Wires and gates run along its lines, contacts and vias are at its points.

From below:

- **Diffusion.** Rectangles in the silicon, of two kinds, p and n, three or four steps high. They lie in rows, one above the
  other.
- **Poly.** Thin vertical lines above the diffusion. Where a line crosses a diffusion there is a *transistor*: the line is
  its gate, and the diffusion to the left and to the right of it are its two ends. There is no diffusion right under a
  gate. Most gates are about 0.45 steps wide; a few are five times as wide, and such a transistor conducts five times worse.
- **Contacts** connect the first metal with a diffusion or with a poly line below.
- **Metal 1**, **metal 2** and in some chips **metal 3**: wires, about half a step wide. Wires of one layer are connected
  where they touch. **Vias** connect a layer of metal with the next one.
- **Pads** are the terminals of the chip: squares of ten by ten points of the grid, in all metals but the first, connected
  with each other.
- **Supply wires** (the nets `VDD` and `GND`) are wider than the others: one along every row of transistors in the first
  metal, and vertical ones in the second metal.

What can be relied on:

- A wire ends only at a contact, a via or a pad. Only supply wires may end anywhere.
- Every contact has a wire of the first metal on it, and every via has metal above and below. No via is right above a
  contact.
- No two ways lead from one point of a net to another, except in the supply nets.

## 2. How the photographs were taken

The first photographs show the chip as it is, with the uppermost metal. Then this metal was etched off, the chip was cleaned
and photographed again, and so on down to the silicon. `layer` in `photos.csv` says what is on top:

| `layer` | bright | dark |
|---|---|---|
| `metal3`, `metal2`, `metal1` | the wires; brighter still are the remains of the vias that led to the metal that is gone | the insulator between the wires; a dark spot in a wire is a contact or a via that leads down |
| `poly` | the gates | diffusions, a little; holes of the contacts, much |
| `diffusion` | the silicon in between, also where a gate was | n diffusions, and darker still, p diffusions |

What lies below shines through a little. So every contact and every via shows twice: as a dark spot in the metal above it,
and as a hole or a bright dot in the layer below.

**The camera.** The photographs overlap by about 12 %. A pixel is 0.1 µm, give or take half a percent. `x_um` and `y_um` say
where the table was told to put the middle of the photograph (x to the right, y up); it stops up to 0.9 µm beside that,
in both directions. All photographs of a layer were taken in one go: with the same angle, up to a degree away from the edge
of the chip, with the same magnification, and with the same light, which is not even. The lens bends straight lines a little,
in the same way for the whole chip. Dirt on the camera is at the same place in all photographs of a layer. Every photograph
has its own focus, brightness and noise.

**Accidents.** The chip has seen some. There is *dust*: irregular dark specks, up to three steps wide. There are *flakes*:
bright pieces of the metal that should have been etched off. There are *scratches*, long, thin and dark. And here and there
the acid has eaten into the wires, and they are fainter. After every step the chip was cleaned, so nothing is hidden at the
same place in two layers. If one of the two photographs of a contact or a via is spoiled, the other is clear.

## 3. What is hidden

Every speck and every flake on a layer of metal hides a piece of the wires, and all of it can be worked out:

- The rules at the end of section 1 say that something is missing: a wire ends in nothing, a contact has no wire.
- The wires are as simple as possible. Let every step of hidden wire cost ¼, every corner 2, every branch 2 (½ in a supply
  net), and every U-turn, where a wire comes back beside itself at most six steps away, 2 more.
- The circuit makes sense: every gate is driven; every net that drives a gate can be pulled up as well as down; no net is
  pulled up and down at the same time by transistors of equal strength, whatever the inputs are; low levels come through n
  and high levels through p transistors; no transistor ends in nothing.

Of all ways to complete the wires that obey the rules and give such a circuit, the true one costs least, and by a clear
margin: every way that connects something else costs at least 1.6 more. But often there is a cheaper one that gives another
circuit, which makes no sense.

## 4. What the circuit does

The levels are high (`VDD`, 1) and low (`GND`, 0). An n transistor connects its two ends while its gate is high, a p transistor
while its gate is low. A net takes the level of what it is connected with. If it is connected with both levels, the stronger
way wins; an n transistor conducts twice as well as a p transistor, and one with a wide gate five times worse than the
others of its kind. A net that is connected with nothing keeps its level: some makers build flip-flops that remember a bit
only by the charge on a net, others by a loop with a weak inverter that has to be overpowered.

The program is asked about pulses of the clock. For every row of `inputs.csv`:

1. The clock (pad `clk`) is low. The inputs take the levels of the row.
2. When everything has settled, the outputs are read: this is the row of the output.
3. The clock goes high, and everything settles again. Then it goes low for the next row.

All flip-flops change when the clock goes high. The first two rows reset the chip (`rst` = 1); before that its state is not
known.

## 5. The files of a case

- `photos/*.jpg` – the photographs, 640 × 480 pixels, grey.
- `photos.csv` – `photo` (name of the file), `layer`, `x_um`, `y_um`. The layers come from above to below.
- `pads.csv` – `pad` (name), `kind` (`supply`, `input` or `output`), `x_um`, `y_um`: the middle of the pad.
- `inputs.csv` – a column for every input pad except `clk`, a row for every pulse of the clock, 250 to 1,800 of them.

## 6. The output

A CSV file with a header line: a column for every output pad, in any order, and a row for every row of `inputs.csv`, with the
levels 0 or 1 as in step 2. The examples have such a file, `expected.csv`. In it `-` marks what does not count: the two rows of
the reset.

## 7. Grading

The program is run on 15 other chips by other makers. It gets nothing but the files of the case, and has 300 s for each, on
one core. All 15 have to be right: every output in every row.

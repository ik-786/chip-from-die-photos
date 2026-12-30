# chip-from-die-photos

[![CI](https://github.com/ik-786/chip-from-die-photos/actions/workflows/ci.yml/badge.svg)](https://github.com/ik-786/chip-from-die-photos/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.11-blue) ![format](https://img.shields.io/badge/format-Terminal--Bench%20%2F%20Harbor-lightgrey) ![license](https://img.shields.io/badge/license-MIT-lightgrey)

**An unknown chip was etched away layer by layer and photographed after every step. What does it do? Write a program that
gets nothing but the photographs and says what the outputs of the chip show, in every cycle of the clock, for chips that it
has never seen.**

An agent benchmark task in the [Terminal-Bench](https://www.tbench.ai/) / Harbor format, from hardware reverse engineering.
The agent gets a description of how such chips are made and photographed, and three chips with their answers. Its program is
then run on 15 other chips by other makers, with 670 to 1,770 transistors each. All 15 have to be right.

![From photographs to a running circuit](docs/chip.gif)

The first example: 64 photographs of four layers, 748 transistors, 29 places where something hides the wires. It is a counter
that can be set, but nobody says so. What the lamps show at the end was read from the photographs alone.

**Three examples right, three chips of fifteen right.** A frontier agent (Opus 5.6) had the task description, the three examples
and two hours. Its program has almost 1,900 lines. It straightens the photographs, reads wires, contacts and gates, completes what is
hidden by the rules of the specification, and simulates the transistors. The agent even took new photographs of the examples,
with other dust and another lens, to test itself. In the end every row of the three examples was right.

On the 15 chips it has never seen it is right on `cipher`, `servo` and `sine`. On the other twelve something is connected
wrongly somewhere, and between 72 and nearly 100 percent of the cycles are wrong. Nothing in the output says so.

| | rows that are wrong | | rows that are wrong | | rows that are wrong |
|---|---|---|---|---|---|
| `cipher` | **none** | `gcd` | 408 of 420 | `servo` | **none** |
| `cpu` | 402 of 420 | `morse` | 427 of 460 | `sine` | **none** |
| `crc` | 304 of 420 | `multiply` | 466 of 600 | `sorter` | 272 of 300 |
| `dice` | 240 of 300 | `nim` | 375 of 420 | `stopwatch` | 1,219 of 1,500 |
| `elevator` | 377 of 420 | `root` | 443 of 560 | `traffic` | 498 of 500 |

## Why it is hard

One wrong connection among some ten thousand gives another circuit, and nothing in the photographs says where it is. So this is
not a matter of recognising most of it.

- **The photographs have to fit to a fraction of a wire.** They are crooked, the lens bends them, and the table under the
  microscope is up to a whole step of the grid beside the place it was sent to. The wires look the same after a step to the
  side. Whoever is one step off gets contacts that lead to the neighbour.
- **Dirt looks like a circuit.** A flake of metal is as bright as a wire and joins two of them, dust cuts one in half, a
  scratch crosses fifty. Some wires are half eaten away.
- **The hidden wires decide.** Every speck hides a few steps of wire. What was there can be worked out, but not by drawing the
  simplest wires: on every chip, some of the specks were put exactly where these give another circuit. The right ones are the
  simplest that give a circuit which *makes sense*: every gate is driven, every net can go high and low, nothing works against
  each other. A program has to understand transistors before it can see all the wires.
- **There are no logic gates in a photograph.** Every maker has its own cells, and four kinds of flip-flops are in use. One of
  them remembers a bit by nothing but the charge on a wire, another by a loop with a weak inverter that has to be overpowered.
  Who looks for known patterns, or simulates ones and zeros, gets stuck there.

![A place where the simplest wires are wrong](docs/hidden.png)

From the first example. A flake hides how four contacts are connected. With the simplest wires, two p transistors can pull the
blue net up, and nothing can ever pull it down. The right ones are two steps longer, and every net can go both ways.

## How the answers are known

The truth never went through the photographs, nor through the transistors:

1. Every chip begins as Verilog: a [square root](fab/designs/root.v), a [processor with its program](fab/designs/cpu.v), a
   [beacon that blinks in Morse code](fab/designs/morse.v), a [player of Nim](fab/designs/nim.v) and so on. The stored output
   is a simulation of this Verilog by Yosys (CXXRTL).
2. [`fab/`](fab) makes a chip of it: synthesis with Yosys, a new library of cells for every maker, placement, wiring, and the
   rectangles of every layer. [`fab/photos.py`](fab/photos.py) is the microscope and the bad luck.
3. Two programs that know nothing about `fab/` look at the drawing ([`dev/check_layouts.py`](dev/check_layouts.py), repeated in
   CI). [KLayout](https://www.klayout.de/) extracts the transistors from the rectangles and finds, for all 18 chips, the same
   circuit as the one that was synthesised. These transistors, simulated as switches, give the stored output in every cycle.
4. Nothing hidden is a matter of luck. While dust falls on the chip, [`fab/riddles.py`](fab/riddles.py) asks for every speck
   whether the wires below can still be worked out, by the rules that the agent is told. Every other way to complete them has
   to be worse by a clear margin, also if two places are wrong at once. If not, the speck falls somewhere else.
5. The input signals leave no room for mistakes: with every net held high, and then low, 98 % of 5,784 faults show at an
   output ([`dev/check_inputs.py`](dev/check_inputs.py), repeated in CI).

## The chips

| | What it does | transistors | contacts and vias | metals | its flip-flops keep a bit by | photographs |
|---|---|---|---|---|---|---|
| [`counter`](fab/designs/counter.v) (example) | counts up or down, can be set | 748 | 1,862 | 2 | two loops, opened by the clock | 64 |
| [`uart`](fab/designs/uart.v) (example) | sends bytes with start, parity and stop bits | 870 | 2,207 | 3 | a loop with a weak inverter | 60 |
| [`lock`](fab/designs/lock.v) (example) | a lock with four keys and an alarm | 508 | 1,267 | 2 | charge on a wire | 48 |
| [`traffic`](fab/designs/traffic.v) | traffic lights with a button for pedestrians | 672 | 1,739 | 2 | a loop with a weak inverter | 48 |
| [`dice`](fab/designs/dice.v) | two dice that roll while the button is down | 724 | 1,866 | 2 | six NAND gates | 48 |
| [`crc`](fab/designs/crc.v) | CRC-16 of a stream of bits | 898 | 2,149 | 3 | two loops, opened by the clock | 60 |
| [`gcd`](fab/designs/gcd.v) | greatest common divisor by subtraction | 1,080 | 2,853 | 2 | a loop with a weak inverter | 80 |
| [`morse`](fab/designs/morse.v) | a beacon that says HELLO WORLD in Morse code | 700 | 1,732 | 3 | charge on a wire | 60 |
| [`elevator`](fab/designs/elevator.v) | an elevator for four floors | 718 | 1,810 | 3 | two loops, opened by the clock | 60 |
| [`stopwatch`](fab/designs/stopwatch.v) | three digits on seven segments | 1,189 | 3,051 | 2 | charge on a wire | 80 |
| [`nim`](fab/designs/nim.v) | plays Nim with three heaps, and wins if it can | 1,660 | 4,483 | 3 | six NAND gates | 100 |
| [`servo`](fab/designs/servo.v) | moves two servos slowly | 1,514 | 3,906 | 3 | a loop with a weak inverter | 100 |
| [`cipher`](fab/designs/cipher.v) | a stream cipher of three shift registers | 1,230 | 3,103 | 2 | charge on a wire | 80 |
| [`root`](fab/designs/root.v) | square root of ten bits | 1,276 | 3,219 | 3 | a loop with a weak inverter | 75 |
| [`sine`](fab/designs/sine.v) | a sine wave of any frequency | 1,030 | 2,511 | 2 | two loops, opened by the clock | 80 |
| [`sorter`](fab/designs/sorter.v) | keeps the four largest numbers in order | 1,017 | 2,637 | 3 | charge on a wire | 60 |
| [`multiply`](fab/designs/multiply.v) | multiplies and adds up | 1,764 | 4,320 | 3 | two loops, opened by the clock | 100 |
| [`cpu`](fab/designs/cpu.v) | a processor of four bits with 16 instructions | 1,468 | 3,887 | 3 | six NAND gates | 60 |

Photographs have 640 × 480 pixels. The three examples and the 15 chips of the test come from 18 makers, each with cells of its
own.

[`SPEC.md`](environment/app/docs/SPEC.md) tells the agent all that can be relied on: the grid, the layers and what they look
like, the camera, the accidents, the rules by which hidden wires can be worked out, how a transistor behaves, and the files.

## The reference solution

[`solution/read_chip.py`](solution/read_chip.py) needs numpy, scipy and OpenCV, and about a minute per chip.

1. **The grid in every photograph.** Wires and gates lie on a square grid, so every photograph has two waves in it. Their
   length and direction give magnification and angle, a common curvature the lens, their phases the position within a step.
2. **Whole steps.** Overlaps decide, then the layers check each other: a hole in the poly belongs to a dimple in the metal
   above it, and the edge of the die is at the same place in all layers.
3. **Everything that is known is predicted.** From the wires, contacts and vias found so far the program calculates what the
   whole layer should look like. What is left over is dirt, and near dirt every single piece of wire is asked again: does the
   photograph fit better with it or without it? Dust makes only darker and a flake only brighter, so half of the evidence
   survives.
4. **Contacts and vias** show in two photographs. All that can be at one point of the grid is decided together.
5. **Rows of transistors** are read like a line of text: nothing, silicon, gate, silicon, with the most probable sequence.
6. **Hidden places.** For each of them all ways to complete the wires are tried, from the simplest on, and judged by the
   circuit that comes out. Places depend on each other, so the clearest comes first, everything else counts as unknown until
   its turn, and at last all are asked again, alone, in pairs and in threes.
7. **The circuit runs** as a network of switches with resistances and charges, without any idea of gates or flip-flops.

## Validation

The reference scores 1, an empty submission 0. 12 wrong programs, each of them the reference with one or two small edits
([`validation/wrong_solutions.py`](validation/wrong_solutions.py)), all score 0. CI runs them again, to save time on three of
the 15 chips only. "Too slow" is more than the 300 seconds that a chip may take: where nothing fits, the search goes on and on.

| program | what it misses | traffic | morse | elevator |
|---|---|---|---|---|
| the reference | | right | right | right |
| `nearest_step` | Shifts every photograph to the nearest step of the grid. The table is up to a whole step off. | too slow | too slow | too slow |
| `layers_alone` | Every layer is put together by itself, and nobody looks whether the contacts of two layers meet. | too slow | too slow | too slow |
| `one_look` | Looks for contacts only in the metal, not at the holes below it. Some of them lie under dust. | wrong | wrong | wrong |
| `flakes_are_metal` | Takes flakes for a part of the wires that they lie on. | too slow | too slow | too slow |
| `what_you_see` | A wire that cannot be seen is not there. | wrong | wrong | too slow |
| `fewest_steps` | The shortest wire is the right one, corners and branches cost nothing. | wrong | right | right |
| `no_circuit` | Takes the simplest wires and never asks whether the circuit makes sense. | wrong | wrong | too slow |
| `reading_order` | Completes the hidden places from left to right instead of the clearest first, and never comes back. | wrong | wrong | too slow |
| `pads_apart` | Forgets that a pad connects all upper metals. | right | wrong | wrong |
| `equal_strength` | Does not see that some transistors have a wide gate, and are weak. | wrong | right | right |
| `no_charge` | A net that is connected with nothing is low. | right | wrong | right |
| `after_the_pulse` | Reads the outputs when the clock is high, one step too late. | wrong | wrong | wrong |

The reference is right on all 18 chips of the task, but it is not perfect. The workflow "More chips" draws other chips, by
makers that it has never seen. In the last run it was right in every cycle on 29 of 40: on 14 of 20 with two metals, and on 15
of 20 with three. One wrong wire is enough to lose a chip.

Before that run, an earlier version had been right on 31 of 39 other chips. Its mistakes on 40 more were then studied one by one:
gates under dust, a signal pad taken for a part of the supply wire next to it, a doubtful via at the end of a hidden wire. That
brought it from 29 to 34 of those 40, but chips that a program was corrected with are no test of it. The 29 of 40 above are.

## Layout

```text
instruction.md                  the task statement the agent sees
task.toml                       metadata and limits
environment/Dockerfile          python:3.11-slim with numpy, scipy, Pillow and OpenCV
environment/app/docs/SPEC.md    chips, photographs, what is hidden, how circuits behave, files, grading
environment/app/examples/       three chips with their answers
solution/read_chip.py           reference solution (oracle)
tests/chips/                    the 15 hidden chips, one zip archive per layer and one with the tables
tests/test_outputs.py           runs and grades
tests/check.py                  compares an answer with the truth
tests/sandbox.py                the case, the standard library, numpy, scipy, Pillow and OpenCV, nothing else; one core
fab/                            the factory: designs, cells, synthesis, placement and wiring, masks, microscope, accidents
validation/wrong_solutions.py   the wrong programs, as exact edits of the reference
dev/                            makes the chips, checks them with other tools, new chips, figures
scripts/run_local.py            runs the task, the wrong programs and other chips without Docker
```

## Running it

With Docker:

```bash
docker build -t task-env environment
# reference solution, expect 1
docker run --rm -v "$PWD/tests:/tests" -v "$PWD/solution:/solution" task-env \
  bash -c "bash /solution/solve.sh && bash /tests/test.sh; cat /logs/verifier/reward.txt"
# no program, expect 0
docker run --rm -v "$PWD/tests:/tests" task-env bash -c "bash /tests/test.sh; cat /logs/verifier/reward.txt"
```

Without Docker (Python 3.11, numpy, scipy, Pillow, OpenCV, pytest), from the repository root:

```bash
python solution/read_chip.py environment/app/examples/example_1 outputs.csv
python scripts/run_local.py --oracle
python scripts/run_local.py --solution my_program.py
# with gcc, yowasp-yosys and klayout as well:
python dev/make_chips.py --check uart                      # from Verilog to photographs again, and compare
python dev/check_layouts.py                                # KLayout and a simulation of the transistors agree with the Verilog
python dev/new_chips.py chips 1 5                          # five chips by makers that nobody knows ...
python scripts/run_local.py --score my_program.py chips    # ... and how a program does on them
```

## Notes

- The answers are public in this repository, so the 15 chips suit demonstration and agent development. For a private
  benchmark let `dev/new_chips.py` make new ones: it checks every speck in the same way.
- These are drawings of chips, not chips. Real ones have millions of transistors, wires off the grid, electron microscopes
  instead of photographs, and preparation that destroys more than dust does. What the task keeps is the core of the work: many
  layers that have to fit, no tolerance for mistakes, and the need to understand the circuit in order to see it.

## Related work

- [Degate](https://github.com/DegateCommunity/Degate) and [HAL](https://github.com/emsec/hal) are tools for people who do this
  by hand, for the images and for the netlist.
- [Visual 6502](http://www.visual6502.org/) runs a famous processor as a network of transistors traced from photographs of its
  die. The simulation of the reference works in the same spirit, with strengths and charges.

## License

MIT

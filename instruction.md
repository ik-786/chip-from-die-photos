# Say what a chip does from photographs of its layers

An unknown chip was etched away layer by layer, and photographed under a microscope after every step: the metals, the
gates, the silicon. The photographs overlap, they are a little crooked, there is dust on them, and some of the wires are hidden.
What does the chip do?

Write `/app/read_chip.py`, a program that finds out:

```
python /app/read_chip.py CASE_DIR OUTPUT.csv
```

It gets the photographs, where they were taken, the names of the pads and a list of input signals, and writes what the
outputs of the chip show in every cycle of the clock.

- `/app/docs/SPEC.md` describes how the chips are made, how the photographs were taken, what is hidden and how it can be
  worked out, how the circuits behave, the files, the output and the grading.
- `/app/examples` has three chips, each with the correct output in `expected.csv`.

Your program will be run on 15 other chips by other makers, with 500 to 1,800 transistors each. One wrong connection among
thousands gives another circuit. All 15 have to be right, in every cycle.

Use a single file, Python 3.11, and nothing but the standard library, numpy, scipy, Pillow and OpenCV. A run may take 300
seconds on one core.

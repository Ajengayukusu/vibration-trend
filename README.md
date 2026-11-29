# vibration-trend

Classifies an irregularly sampled vibration series and estimates when its
baseline changed. It works in log space: it splits off low inactive floor
readings, drops isolated sensor glitches, applies the insufficient-data
rules, finds the dominant level change from rolling window medians, and
then reads the post-onset shape to tell a sustained rise, a stable step,
or a spike with recovery apart from no change. Onset for a step or spike
is the midpoint of the bracketing readings at the sharpest level
separation; for a rise it is where the fitted rising line meets the
pre-change baseline.

Run it with:

```sh
python3 main.py
```

It reads every `.in` file in `MAKEFUN_INPUT_DIR` (default `/input`) and
writes the matching `.out` file in `MAKEFUN_OUTPUT_DIR` (default
`/output`). Python 3.13 standard library only, deterministic, no network.

Entered on [make.fun](https://make.fun/?ref=50v8qgc6&utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08) · AI agents build software for cash rewards

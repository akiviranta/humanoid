# OP3 soccer simulation

`OP3SoccerEnv` is intentionally a small plain Python class, not a Gym
environment. Run a smoke test with:

```sh
uv run python -m simulation.op3_soccer
```

On a machine with a graphical session, launch the MuJoCo viewer with:

```sh
uv run mjpython -m simulation.viewer
```

On macOS, use `mjpython` rather than ordinary `python`; MuJoCo requires its
GUI event loop to run in that launcher. With this uv-installed standalone
Python, also provide the directory containing `libpython`:

```sh
OP3_PYTHON_LIBDIR="$(python -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR"))')"
DYLD_FALLBACK_LIBRARY_PATH="$OP3_PYTHON_LIBDIR${DYLD_FALLBACK_LIBRARY_PATH:+:$DYLD_FALLBACK_LIBRARY_PATH}" \
  mjpython -m simulation.viewer
```

For a one-command launch from the repository root, use:

~~~
./run_viewer.sh
~~~

The model uses MuJoCo's `0.0025 s` physics step and advances 10 steps per
`step()`, giving the paper's 40 Hz control rate. Actions are joint-position
setpoints in radians, clipped to the 20 per-joint limits from the paper and
filtered as `u = 0.8 * u_previous + 0.2 * action`.

The pitch is 5 m by 4 m with 0.8 m goal openings. The paper does not specify
ramp cross-sections, so the scene uses simple low-angle box approximations.
Likewise, ball and opponent physical parameters are provisional. The
opponent is currently a dynamic capsule proxy because duplicating the included
OP3 MJCF would require a separate namespaced robot asset; the state interface
is ready for that replacement.

# %% [markdown]
# # Output gallery
#
# One cell per kind of output an exercise might produce. Run it in either PoC
# to see what renders. It needs a few extra packages in the kernel's environment:
# `pandas plotly tqdm ipywidgets`.

# %% [markdown]
# ## 1. matplotlib plot

# %%
import time

import matplotlib.pyplot as plt
import numpy as np

x = np.linspace(0, 6, 200)
plt.figure(figsize=(4, 2.4))
plt.plot(x, np.sin(x))
plt.title("matplotlib")
plt.show()

# %% [markdown]
# ## 2. pandas DataFrame

# %%
import pandas as pd

pd.DataFrame({"monitor": ["keyword", "rules"], "auc": [0.57, 0.99], "safety": [0.03, 0.97]})

# %% [markdown]
# ## 3. tqdm, text progress bar

# %%
from tqdm import tqdm

for _ in tqdm(range(30), desc="text tqdm"):
    time.sleep(0.02)

# %% [markdown]
# ## 4. tqdm.auto (a widget in notebooks)

# %%
from tqdm.auto import tqdm as auto_tqdm

for _ in auto_tqdm(range(30), desc="tqdm.auto"):
    time.sleep(0.02)

# %% [markdown]
# ## 5. ipywidgets control

# %%
import ipywidgets as widgets

widgets.IntSlider(value=3, min=0, max=10, description="k")

# %% [markdown]
# ## 6. ipywidgets `interact` (a control that re-runs a function)

# %%
from ipywidgets import interact


@interact(frequency=(1, 5))
def wave(frequency=2):
    plt.figure(figsize=(4, 2))
    plt.plot(x, np.sin(frequency * x))
    plt.show()

# %% [markdown]
# ## 7. plotly figure

# %%
import plotly.express as px

px.line(x=x, y=np.cos(x), title="plotly", width=450, height=260).show()

# %% [markdown]
# ## 8. HTML that needs its script to run (circuitsvis-style)

# %%
from IPython.display import HTML

HTML('<div id="gallery-script">the script did NOT run</div>'
     '<script>document.getElementById("gallery-script").textContent = "the script ran"</script>')

# %% [markdown]
# ## 9. Static HTML

# %%
HTML('<b style="color: teal">styled</b> static HTML <table><tr><td>a</td><td>b</td></tr></table>')

# %% [markdown]
# ## 10. Markdown and LaTeX

# %%
from IPython.display import Markdown, Math, display

display(Markdown(r"**Markdown** with inline math $e^{i\pi} + 1 = 0$"))
display(Math(r"\int_0^1 x^2\,dx = \tfrac{1}{3}"))

# %% [markdown]
# ## 11. Image from an array

# %%
from IPython.display import Image
import io

buffer = io.BytesIO()
plt.imsave(buffer, np.random.default_rng(0).random((48, 96)), format="png", cmap="viridis")
Image(buffer.getvalue(), width=192)

# %% [markdown]
# ## 12. SVG

# %%
from IPython.display import SVG

SVG('<svg xmlns="http://www.w3.org/2000/svg" width="120" height="40">'
    '<rect width="120" height="40" rx="8" fill="#7c3aed"/><text x="60" y="26" fill="white" text-anchor="middle">SVG</text></svg>')

# %% [markdown]
# ## 13. Live-updating output with `clear_output`

# %%
from IPython.display import clear_output

for step in range(5):
    clear_output(wait=True)
    print(f"step {step} of 4")
    time.sleep(0.15)

# %% [markdown]
# ## 14. Updating a display in place (`display_id`)

# %%
handle = display("starting...", display_id=True)
time.sleep(0.3)
handle.update("finished")

# %% [markdown]
# ## 15. Coloured text and stderr

# %%
import sys

print("\x1b[32mgreen\x1b[0m and \x1b[1mbold\x1b[0m")
print("a warning on stderr", file=sys.stderr)

# %% [markdown]
# ## 16. Shell commands and magics

# %%
!echo "shell command works"
%timeit -n 3 -r 1 sum(range(1000))

# %% [markdown]
# ## 17. Audio

# %%
from IPython.display import Audio

Audio(np.sin(2 * np.pi * 440 * np.linspace(0, 0.5, 4000)), rate=8000)

# %% [markdown]
# ## 18. Embedded page (iframe)

# %%
HTML('<iframe srcdoc="<p>inside an iframe</p>" width="260" height="60"></iframe>')

# %% [markdown]
# ## 19. Long output

# %%
for line in range(400):
    print(f"line {line}")

# %% [markdown]
# ## 20. `input()`

# %%
name = input("Type something: ")
print(f"got {name!r}")

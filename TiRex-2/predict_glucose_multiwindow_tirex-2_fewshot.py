"""TiRex-2 few-shot evaluation on the GlucoFM benchmark.

Evaluates a TiRex-2 model finetuned on the few-shot training windows (one 162-step window every 240 steps).
The finetuning itself does not run here: ``tirex-2.md`` describes how the model was trained and how to run this script.

Same windows and metrics as the zero-shot script, with the settings of the finetuned models:
one global glucose scale and no test-time augmentation.
"""

import tirex2_common as base

if __name__ == "__main__":
    base.main(setup=base.finetuned_setup("few-shot"))

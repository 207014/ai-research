"""Text stream environment: raw Unicode symbol stream in, symbols out.

This package is the first **non-visual** production environment.  It plugs into
the same generic subject boundary every other environment uses
(`runtime/body_boundary.py` + `runtime/environment_registry.py`):

* observation = the real external text stream (a declared file/pipe read
  strictly **read-only**, one complete window of raw code points per capture);
* action = emitting raw symbols into a declared **append-only** sink;
* independent verification = this environment's own arithmetic verifier, which
  computes the answer itself and judges the subject's produced symbol sequence.

No external model, no vocabulary, no tokenizer, and no word segmentation exist
anywhere in this package: the observation is a code-point sequence and the
declared encoding is ``value[k] = code_point[k] / code_point_scale``.
"""

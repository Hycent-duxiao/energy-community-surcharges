"""The timeline pipeline: compose configs at run time, run periods, add probes on the recorded
states, retrain, refit the margin, and evaluate, every step writing a provenance manifest (ctraj.provenance) that the
causal check reads before a model or margin is used."""

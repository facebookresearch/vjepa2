# Temporal representation-distance evaluation

A standalone postprocessing utility for pooled V-JEPA embeddings. Supply
embeddings generated from the same encoder, preprocessing, frame sampling and
pooling policy. The original model is unchanged. The input timestamps must be
strictly increasing; mark intended shot cuts with different shot IDs.

Synthetic example (not model inference):

```json
[{"timestamp_seconds":0,"shot_id":"a","embedding":[1,0]},{"timestamp_seconds":1,"shot_id":"a","embedding":[0,1]},{"timestamp_seconds":2,"shot_id":"b","embedding":[1,0]}]
```

Save as clips.json. From this directory:

    python evaluate.py clips.json --threshold 0.5
    python -m unittest test_evaluate

For real embeddings, use the repository's documented checkpoint and
preprocessor examples, then pool encoder tokens using a fixed, documented
method. Export one vector per temporal window and record the model revision,
window length, frame rate, stride and pooling. This utility does not yet run
an encoder or generate perturbations. The calibrate function selects a
threshold on labeled validation pairs; evaluate independently on held-out
clips. Cosine distance is not a definitive quality or identity metric.

An external creative application such as
[CineVerse OS](https://github.com/suhasagg/CineVerse-Agentic-Entertainment-OS)
could use the review candidates. The downstream importer is not implemented.
AI-assisted code; tests, real inference and benchmark measurements are pending.
